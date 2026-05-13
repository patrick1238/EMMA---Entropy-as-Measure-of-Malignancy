import os

os.environ["KMP_DUPLICATE_LIB_OK"] = "TRUE"
os.environ["OMP_NUM_THREADS"] = "1"
os.environ["MKL_NUM_THREADS"] = "1"

print("01 os/env ok", flush=True)

import sys
print(sys.executable, flush=True)
print(sys.version, flush=True)

print("02 pathlib", flush=True)
from pathlib import Path

print("03 basic", flush=True)
import time
import logging
import warnings

print("04 PIL", flush=True)
from PIL import Image

print("05 cellpose", flush=True)
from cellpose import models

print("06 openslide", flush=True)
import openslide

print("07 skimage color", flush=True)
from skimage.color import label2rgb, rgb2gray, rgb2hed

print("08 skimage measure", flush=True)
from skimage.measure import regionprops
from skimage.measure import shannon_entropy

print("09 skimage feature", flush=True)
from skimage.feature import graycomatrix, graycoprops

print("10 skimage morphology", flush=True)
from skimage.morphology import binary_dilation, disk

print("11 scipy", flush=True)
from scipy.ndimage import laplace

print("12 tqdm", flush=True)
from tqdm import tqdm

print("13 numpy", flush=True)
import numpy as np

print("14 matplotlib", flush=True)
import matplotlib.pyplot as plt

print("15 pandas", flush=True)
import pandas as pd

print("16 tifffile", flush=True)
import tifffile

print("IMPORTS DONE", flush=True)

# =========================================================
# SILENCE WARNINGS
# =========================================================
logging.getLogger("cellpose").setLevel(logging.ERROR)
warnings.filterwarnings("ignore")


# =========================================================
# INPUT
# =========================================================
input_dir = Path(input("Enter image folder: ").strip())

if not input_dir.exists():
    raise FileNotFoundError(input_dir)

if not input_dir.is_dir():
    raise NotADirectoryError(input_dir)


# =========================================================
# OUTPUT
# =========================================================
output_dir = Path("./Nuclei_Detection")
overlay_dir = output_dir / "overlays"
csv_dir = output_dir / "per_image_csv"

output_dir.mkdir(exist_ok=True, parents=True)
overlay_dir.mkdir(exist_ok=True, parents=True)
csv_dir.mkdir(exist_ok=True, parents=True)


# =========================================================
# SETTINGS
# =========================================================
px = 0.25  # µm / px

use_gpu = True
pretrained_model = "cpsam"

flow_threshold = 0.6
diameter = None
min_size = 15

wsi_max_dim = 4096

# Cytoplasma/perinuclear ring settings
ring_inner_um = 0.25
ring_outer_um = 2.00

ring_inner_px = max(1, int(round(ring_inner_um / px)))
ring_outer_px = max(ring_inner_px + 1, int(round(ring_outer_um / px)))

# Multi-scale GLCM distances in pixels
glcm_distances = [1, 2, 4, 8]

print("\nSettings")
print(f"Input folder: {input_dir}")
print(f"Output folder: {output_dir}")
print(f"Resolution: {px:.3f} µm/px")
print(f"Model: {pretrained_model}")
print(f"GPU: {use_gpu}")
print(f"Ring: {ring_inner_um:.2f}–{ring_outer_um:.2f} µm")
print(f"GLCM distances: {glcm_distances} px")


# =========================================================
# FILE HANDLING
# =========================================================
def is_image_file(path: Path) -> bool:
    return path.suffix.lower() in [
        ".tif",
        ".tiff",
        ".svs",
        ".ndpi",
        ".mrxs",
        ".scn",
        ".png",
        ".jpg",
        ".jpeg",
    ]


def is_wsi(path: Path) -> bool:
    return path.suffix.lower() in [
        ".svs",
        ".ndpi",
        ".mrxs",
        ".scn",
    ]


# =========================================================
# IMAGE LOADING
# =========================================================
def normalize_uint8(img):
    if img.dtype == np.uint8:
        return img

    img = img.astype(np.float32)
    img -= img.min()

    if img.max() > 0:
        img /= img.max()

    return (img * 255).astype(np.uint8)


def load_standard_image(path: Path):
    img = tifffile.imread(path)

    if img.ndim == 2:
        img = np.stack([img] * 3, axis=-1)

    if img.shape[-1] > 3:
        img = img[..., :3]

    return normalize_uint8(img)


def load_wsi_preview(path: Path):
    slide = openslide.OpenSlide(str(path))
    level = slide.get_best_level_for_downsample(16)
    dims = slide.level_dimensions[level]

    img = slide.read_region((0, 0), level, dims)
    img = np.array(img)[..., :3]

    if max(img.shape[:2]) > wsi_max_dim:
        scale = wsi_max_dim / max(img.shape[:2])
        new_size = (
            int(img.shape[1] * scale),
            int(img.shape[0] * scale),
        )
        img = np.array(Image.fromarray(img).resize(new_size))

    return normalize_uint8(img)


def load_image(path: Path):
    if is_wsi(path):
        return load_wsi_preview(path)

    return load_standard_image(path)


# =========================================================
# CELLPOSE
# =========================================================
def run_cellpose(model, img):
    masks, _, _ = model.eval(
        img,
        diameter=diameter,
        flow_threshold=flow_threshold,
        min_size=min_size,
    )
    return masks


# =========================================================
# TEXTURE FEATURES
# =========================================================
def compute_texture_features(gray_patch):
    gray_patch = gray_patch.astype(np.uint8)

    result = {}

    if gray_patch.max() == 0:
        for d in glcm_distances:
            result[f"texture_contrast_d{d}"] = np.nan
            result[f"texture_homogeneity_d{d}"] = np.nan
            result[f"texture_energy_d{d}"] = np.nan
            result[f"texture_correlation_d{d}"] = np.nan

        result["entropy"] = np.nan
        result["laplacian_var"] = np.nan
        result["intensity_std"] = np.nan

        return result

    for d in glcm_distances:
        glcm = graycomatrix(
            gray_patch,
            distances=[d],
            angles=[0, np.pi / 4, np.pi / 2, 3 * np.pi / 4],
            levels=256,
            symmetric=True,
            normed=True,
        )

        result[f"texture_contrast_d{d}"] = np.nanmean(
            graycoprops(glcm, "contrast")
        )

        result[f"texture_homogeneity_d{d}"] = np.nanmean(
            graycoprops(glcm, "homogeneity")
        )

        result[f"texture_energy_d{d}"] = np.nanmean(
            graycoprops(glcm, "energy")
        )

        result[f"texture_correlation_d{d}"] = np.nanmean(
            graycoprops(glcm, "correlation")
        )

    result["entropy"] = shannon_entropy(gray_patch)
    result["laplacian_var"] = laplace(gray_patch).var()
    result["intensity_std"] = np.std(gray_patch)

    return result


# =========================================================
# NUCLEOLAR FEATURES
# =========================================================
def compute_nucleolar_features(gray_patch, mask_local):
    values = gray_patch[mask_local]

    if values.size < 10:
        return {
            "nucleoli_candidate_count": 0,
            "nucleoli_candidate_area_px2": 0,
            "nucleoli_candidate_area_fraction": np.nan,
            "nucleoli_candidate_mean_intensity": np.nan,
            "nucleoli_candidate_max_intensity": np.nan,
        }

    # In brightfield RGB converted to gray, bright nucleolar-like regions
    # may appear as local high-intensity areas within the nucleus.
    local = gray_patch.copy()
    local[~mask_local] = 0

    threshold = np.percentile(values, 90)
    candidate_mask = (local >= threshold) & mask_local

    candidate_area = int(candidate_mask.sum())

    if candidate_area == 0:
        return {
            "nucleoli_candidate_count": 0,
            "nucleoli_candidate_area_px2": 0,
            "nucleoli_candidate_area_fraction": 0,
            "nucleoli_candidate_mean_intensity": np.nan,
            "nucleoli_candidate_max_intensity": np.nan,
        }

    candidate_labels = tifffile  # placeholder to avoid extra import issue
    from skimage.measure import label

    labeled = label(candidate_mask)
    regions = regionprops(labeled)

    return {
        "nucleoli_candidate_count": len(regions),
        "nucleoli_candidate_area_px2": candidate_area,
        "nucleoli_candidate_area_fraction": candidate_area / values.size,
        "nucleoli_candidate_mean_intensity": np.mean(local[candidate_mask]),
        "nucleoli_candidate_max_intensity": np.max(local[candidate_mask]),
    }


# =========================================================
# CYTOPLASMA / PERINUCLEAR RING FEATURES
# =========================================================
def compute_ring_mask(mask_local):
    outer = binary_dilation(mask_local, disk(ring_outer_px))
    inner = binary_dilation(mask_local, disk(ring_inner_px))

    ring = outer & ~inner

    return ring


def compute_ring_features(
    gray_patch,
    eosin_patch,
    rgb_patch,
    mask_local,
):
    ring = compute_ring_mask(mask_local)

    if ring.sum() == 0:
        return {
            "ring_area_px2": 0,
            "ring_mean_gray": np.nan,
            "ring_std_gray": np.nan,
            "ring_mean_eosin": np.nan,
            "ring_std_eosin": np.nan,
            "ring_mean_r": np.nan,
            "ring_mean_g": np.nan,
            "ring_mean_b": np.nan,
            "ring_std_r": np.nan,
            "ring_std_g": np.nan,
            "ring_std_b": np.nan,
            "nucleus_to_ring_gray_ratio": np.nan,
            "nucleus_to_ring_eosin_ratio": np.nan,
        }

    nucleus_gray = gray_patch[mask_local]
    nucleus_eosin = eosin_patch[mask_local]

    ring_gray = gray_patch[ring]
    ring_eosin = eosin_patch[ring]

    ring_rgb = rgb_patch[ring]

    ring_mean_gray = np.mean(ring_gray)
    ring_mean_eosin = np.mean(ring_eosin)

    return {
        "ring_area_px2": int(ring.sum()),
        "ring_mean_gray": ring_mean_gray,
        "ring_std_gray": np.std(ring_gray),
        "ring_mean_eosin": ring_mean_eosin,
        "ring_std_eosin": np.std(ring_eosin),
        "ring_mean_r": np.mean(ring_rgb[:, 0]),
        "ring_mean_g": np.mean(ring_rgb[:, 1]),
        "ring_mean_b": np.mean(ring_rgb[:, 2]),
        "ring_std_r": np.std(ring_rgb[:, 0]),
        "ring_std_g": np.std(ring_rgb[:, 1]),
        "ring_std_b": np.std(ring_rgb[:, 2]),
        "nucleus_to_ring_gray_ratio": (
            np.mean(nucleus_gray) / ring_mean_gray
            if ring_mean_gray > 0 else np.nan
        ),
        "nucleus_to_ring_eosin_ratio": (
            np.mean(nucleus_eosin) / ring_mean_eosin
            if ring_mean_eosin > 0 else np.nan
        ),
    }


# =========================================================
# FEATURE EXTRACTION
# =========================================================
def measure(masks, img_rgb, path):
    props = regionprops(masks)

    gray = (rgb2gray(img_rgb) * 255).astype(np.uint8)

    hed = rgb2hed(img_rgb)

    hematoxylin = -hed[:, :, 0]
    eosin = -hed[:, :, 1]

    for channel in [hematoxylin, eosin]:
        channel -= channel.min()
        if channel.max() > 0:
            channel /= channel.max()

    hematoxylin = (hematoxylin * 255).astype(np.uint8)
    eosin = (eosin * 255).astype(np.uint8)

    rows = []

    for region in props:
        minr, minc, maxr, maxc = region.bbox

        pad = ring_outer_px + 2

        minr_p = max(0, minr - pad)
        minc_p = max(0, minc - pad)
        maxr_p = min(masks.shape[0], maxr + pad)
        maxc_p = min(masks.shape[1], maxc + pad)

        mask_patch = masks[minr_p:maxr_p, minc_p:maxc_p]
        mask_local = mask_patch == region.label

        gray_patch = gray[minr_p:maxr_p, minc_p:maxc_p].copy()
        hematoxylin_patch = hematoxylin[minr_p:maxr_p, minc_p:maxc_p].copy()
        eosin_patch = eosin[minr_p:maxr_p, minc_p:maxc_p].copy()
        rgb_patch = img_rgb[minr_p:maxr_p, minc_p:maxc_p].copy()

        gray_nucleus_only = gray_patch.copy()
        gray_nucleus_only[~mask_local] = 0

        hematoxylin_nucleus_only = hematoxylin_patch.copy()
        hematoxylin_nucleus_only[~mask_local] = 0

        eosin_nucleus_only = eosin_patch.copy()
        eosin_nucleus_only[~mask_local] = 0

        texture = compute_texture_features(gray_nucleus_only)
        chromatin_texture = compute_texture_features(hematoxylin_nucleus_only)
        chromatin_texture = {
            f"hematoxylin_{k}": v
            for k, v in chromatin_texture.items()
        }

        nucleoli = compute_nucleolar_features(
            gray_patch=gray_patch,
            mask_local=mask_local,
        )

        ring_features = compute_ring_features(
            gray_patch=gray_patch,
            eosin_patch=eosin_patch,
            rgb_patch=rgb_patch,
            mask_local=mask_local,
        )

        area_um2 = region.area * (px ** 2)
        perimeter_um = region.perimeter * px

        circularity = (
            4 * np.pi * region.area / (region.perimeter ** 2)
            if region.perimeter > 0 else np.nan
        )

        row = {
            "path": str(path),
            "cellid": region.label,

            "x_px": region.centroid[1],
            "y_px": region.centroid[0],
            "x_um": region.centroid[1] * px,
            "y_um": region.centroid[0] * px,

            "area_um2": area_um2,
            "perimeter_um": perimeter_um,
            "equivalent_diameter_um": region.equivalent_diameter * px,
            "major_axis_um": region.major_axis_length * px,
            "minor_axis_um": region.minor_axis_length * px,

            "eccentricity": region.eccentricity,
            "solidity": region.solidity,
            "extent": region.extent,
            "orientation": region.orientation,
            "circularity": circularity,

            "mean_intensity_gray": np.mean(gray_patch[mask_local]),
            "std_intensity_gray": np.std(gray_patch[mask_local]),

            "mean_hematoxylin": np.mean(hematoxylin_patch[mask_local]),
            "std_hematoxylin": np.std(hematoxylin_patch[mask_local]),

            "mean_eosin": np.mean(eosin_patch[mask_local]),
            "std_eosin": np.std(eosin_patch[mask_local]),
        }

        row.update(texture)
        row.update(chromatin_texture)
        row.update(nucleoli)
        row.update(ring_features)

        rows.append(row)

    return pd.DataFrame(rows)


# =========================================================
# OUTPUT
# =========================================================
def save_overlay(img, masks, outpath):
    overlay = label2rgb(
        masks,
        image=img,
        bg_label=0,
    )

    plt.figure(figsize=(12, 12))
    plt.imshow(overlay)
    plt.axis("off")
    plt.tight_layout()

    plt.savefig(
        outpath,
        dpi=300,
        bbox_inches="tight",
        pad_inches=0,
    )

    plt.close()


# =========================================================
# MAIN
# =========================================================
files = sorted([
    path
    for path in input_dir.iterdir()
    if is_image_file(path)
])

if len(files) == 0:
    raise FileNotFoundError(
        f"No image files found in {input_dir}"
    )

model = models.CellposeModel(
    gpu=use_gpu,
    pretrained_model=pretrained_model,
)

print(f"Cellpose device: {model.device}")
print(f"Found {len(files)} image(s)")
print(f"Start time: {time.strftime('%Y-%m-%d %H:%M:%S')}\n")

start_time = time.time()
all_tables = []

pbar = tqdm(
    files,
    desc="Processing",
    unit="image",
)

for path in pbar:
    image_start = time.time()

    try:
        img = load_image(path)
        masks = run_cellpose(model, img)

        df = measure(
            masks=masks,
            img_rgb=img,
            path=path,
        )

        overlay_path = overlay_dir / f"{path.stem}_overlay.png"
        csv_path = csv_dir / f"{path.stem}_measurements.csv"

        save_overlay(
            img,
            masks,
            overlay_path,
        )

        df.to_csv(
            csv_path,
            index=False,
        )

        if len(df) > 0:
            all_tables.append(df)

        image_time_min = (time.time() - image_start) / 60

        pbar.set_postfix({
            "last_min": f"{image_time_min:.1f}",
            "cells": len(df),
        })

    except Exception as error:
        error_log = output_dir / "errors.log"

        with open(
            error_log,
            "a",
            encoding="utf-8",
        ) as f:
            f.write(
                f"{path.name}\t{repr(error)}\n"
            )

        continue


if len(all_tables) > 0:
    df_all = pd.concat(
        all_tables,
        ignore_index=True,
    )

    combined_csv = output_dir / "measurements_combined.csv"

    df_all.to_csv(
        combined_csv,
        index=False,
    )


end_time = time.time()

print(
    f"\nDone in "
    f"{(end_time - start_time) / 60:.2f} min"
)

print(f"Output folder: {output_dir}")