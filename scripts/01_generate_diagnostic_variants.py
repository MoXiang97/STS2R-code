import argparse
import csv
import os
import shutil
import sys
from collections import defaultdict

import numpy as np
from tqdm import tqdm


PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(PROJECT_ROOT)

from modules.pc_io import load_txt_pointcloud, save_npy_pointcloud
from modules.aug_boundary_mark import apply as boundary_mark_augment
from modules.aug_general import apply as general_augment
from modules.aug_shape import apply as shape_augment
from modules.aug_line import apply as line_augment
from modules.aug_physical import apply as physical_augment
from modules.aug_panel import apply as panel_augment, load_image_rgb255, load_image_rgba255


INPUT_DIR = os.path.join(PROJECT_ROOT, "assets", "Base_Perfect_scan_60CAD")
OUTPUT_ROOT = os.path.join(PROJECT_ROOT, "outputs", "Generated_diagnostic_1000")
IMAGES_DIR = os.path.join(PROJECT_ROOT, "assets", "Textures")
SOLE_IMAGES_DIR = os.path.join(PROJECT_ROOT, "assets", "Textures_sole")
LOGO_IMAGES_DIR = os.path.join(PROJECT_ROOT, "assets", "Textures_logo")

TARGET_PER_STYLE = 100
MAX_IMAGE_EDGE = 768
DEFAULT_SEED = 20260629

VARIANTS = [
    ("D01_Base1000", "Base + boundary mark + general jitter"),
    ("D02_App1000", "D01 + panel/texture/logo appearance"),
    ("D03_AppGeo1000", "D02 + shape and line geometry"),
    ("D04_AppGeoPhys1000", "D03 + physical degradation"),
]


def style_id(path):
    return os.path.basename(path).split("-", 1)[0]


def collect_pointclouds():
    files = []
    for root, _, filenames in os.walk(INPUT_DIR):
        for filename in filenames:
            if filename.lower().endswith(".txt"):
                files.append(os.path.join(root, filename))
    files.sort()
    by_style = defaultdict(list)
    for path in files:
        by_style[style_id(path)].append(path)
    for items in by_style.values():
        items.sort()
    return dict(sorted(by_style.items()))


def collect_image_paths(folder):
    out = []
    if not os.path.exists(folder):
        return out
    for root, _, files in os.walk(folder):
        for fn in files:
            if fn.lower().endswith((".jpg", ".jpeg", ".png", ".bmp", ".webp")):
                out.append(os.path.join(root, fn))
    out.sort()
    return out


def load_texture_assets():
    print(f"Loading background textures from {IMAGES_DIR}...")
    image_list = []
    for path in tqdm(collect_image_paths(IMAGES_DIR), desc="BG textures"):
        img = load_image_rgb255(path, MAX_IMAGE_EDGE)
        if img is not None:
            image_list.append(img)

    print(f"Loading sole textures from {SOLE_IMAGES_DIR}...")
    sole_image_list = []
    for path in tqdm(collect_image_paths(SOLE_IMAGES_DIR), desc="Sole textures"):
        img = load_image_rgb255(path, MAX_IMAGE_EDGE)
        if img is not None:
            sole_image_list.append(img)

    print(f"Loading logo textures from {LOGO_IMAGES_DIR}...")
    logo_image_list = []
    for path in tqdm(collect_image_paths(LOGO_IMAGES_DIR), desc="Logo textures"):
        img = load_image_rgba255(path, MAX_IMAGE_EDGE)
        if img is not None:
            logo_image_list.append(img)

    print(
        "Texture assets loaded: "
        f"background={len(image_list)}, sole={len(sole_image_list)}, logo={len(logo_image_list)}"
    )
    return image_list, sole_image_list, logo_image_list


def variants_per_seed(num_seeds, target_per_style):
    base = target_per_style // num_seeds
    rem = target_per_style % num_seeds
    return [base + (1 if i < rem else 0) for i in range(num_seeds)]


def apply_pipeline(seed_data, variant_name, rng, image_list, sole_image_list, logo_image_list):
    data = np.copy(seed_data)

    if variant_name in {"D03_AppGeo1000", "D04_AppGeoPhys1000"}:
        target_eu_size = int(rng.integers(33, 49))
        data = shape_augment(data, rng, float(rng.uniform(0.1, 1.0)), eu_size=target_eu_size)
        data = line_augment(data, rng, float(rng.uniform(0.1, 1.0)))
        if data is None:
            return None

    data = boundary_mark_augment(data, rng)

    if variant_name in {"D02_App1000", "D03_AppGeo1000", "D04_AppGeoPhys1000"}:
        data = panel_augment(
            data,
            rng,
            image_list=image_list,
            sole_image_list=sole_image_list,
            logo_image_list=logo_image_list,
            lam=float(rng.uniform(0.1, 1.0)),
            mark_boundary=True,
        )

    if variant_name == "D04_AppGeoPhys1000":
        data = physical_augment(data, rng, 1.0)

    data = general_augment(data, rng, float(rng.uniform(0.1, 1.0)))
    return data


def generate_variant(variant_name, description, by_style, image_list, sole_image_list, logo_image_list, seed, overwrite):
    out_dir = os.path.join(OUTPUT_ROOT, variant_name)
    if os.path.exists(out_dir):
        if not overwrite:
            raise FileExistsError(f"Output exists: {out_dir}. Use --overwrite to regenerate.")
        print(f"Cleaning existing output: {out_dir}")
        shutil.rmtree(out_dir, ignore_errors=True)
    os.makedirs(out_dir, exist_ok=True)

    manifest_rows = []
    total_saved = 0
    print(f"\n=== Generating {variant_name}: {description} ===")
    for style, files in by_style.items():
        counts = variants_per_seed(len(files), TARGET_PER_STYLE)
        style_saved = 0
        for seed_idx, (input_path, n_aug) in enumerate(zip(files, counts), start=1):
            seed_data = load_txt_pointcloud(input_path)
            if seed_data is None:
                print(f"Warning: failed to load {input_path}")
                continue

            rel_path = os.path.relpath(input_path, INPUT_DIR)
            base_name = os.path.splitext(rel_path.replace(os.sep, "_"))[0]
            for aug_idx in tqdm(range(1, n_aug + 1), desc=f"{variant_name} {style}-{seed_idx}", leave=False):
                local_seed = seed + total_saved * 1009 + aug_idx * 9173
                rng = np.random.default_rng(local_seed)
                data = apply_pipeline(seed_data, variant_name, rng, image_list, sole_image_list, logo_image_list)
                if data is None:
                    continue
                output_stem = f"{base_name}_diag1000_aug_{aug_idx:02d}_seed{local_seed}"
                output_path = os.path.join(out_dir, f"{output_stem}.npy")
                save_npy_pointcloud(output_path, data)
                style_saved += 1
                total_saved += 1
                manifest_rows.append(
                    {
                        "variant": variant_name,
                        "style": style,
                        "source_file": os.path.basename(input_path),
                        "output_file": os.path.basename(output_path),
                        "seed": local_seed,
                        "points": int(data.shape[0]),
                    }
                )
        print(f"{variant_name} style {style}: saved {style_saved} / target {TARGET_PER_STYLE}")

    manifest_path = os.path.join(out_dir, "_manifest.csv")
    with open(manifest_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(
            f,
            fieldnames=["variant", "style", "source_file", "output_file", "seed", "points"],
        )
        writer.writeheader()
        writer.writerows(manifest_rows)

    print(f"{variant_name}: saved {total_saved} files")
    print(f"Manifest: {manifest_path}")
    if total_saved != TARGET_PER_STYLE * len(by_style):
        print(f"Warning: expected {TARGET_PER_STYLE * len(by_style)} files but saved {total_saved}")


def main():
    global INPUT_DIR, OUTPUT_ROOT, IMAGES_DIR, SOLE_IMAGES_DIR, LOGO_IMAGES_DIR, TARGET_PER_STYLE
    parser = argparse.ArgumentParser(description="Generate diagnostic 1000-sample synthetic variants.")
    parser.add_argument("--seed", type=int, default=DEFAULT_SEED)
    parser.add_argument(
        "--target-per-style",
        type=int,
        default=TARGET_PER_STYLE,
        help="Samples generated for each source shoe style. The paper setting is 100.",
    )
    parser.add_argument("--input-dir", default=INPUT_DIR, help="Canonical virtual source-template directory.")
    parser.add_argument("--output-root", default=OUTPUT_ROOT, help="Root directory for generated variants.")
    parser.add_argument("--textures-dir", default=IMAGES_DIR, help="Panel/background texture directory.")
    parser.add_argument("--sole-textures-dir", default=SOLE_IMAGES_DIR, help="Sole texture directory.")
    parser.add_argument("--logo-textures-dir", default=LOGO_IMAGES_DIR, help="Logo/decal texture directory.")
    parser.add_argument("--overwrite", action="store_true")
    parser.add_argument(
        "--variants",
        nargs="*",
        default=[v[0] for v in VARIANTS],
        choices=[v[0] for v in VARIANTS],
        help="Subset of diagnostic variants to generate.",
    )
    args = parser.parse_args()

    if args.target_per_style < 1:
        parser.error("--target-per-style must be at least 1")
    TARGET_PER_STYLE = args.target_per_style
    INPUT_DIR = os.path.abspath(args.input_dir)
    OUTPUT_ROOT = os.path.abspath(args.output_root)
    IMAGES_DIR = os.path.abspath(args.textures_dir)
    SOLE_IMAGES_DIR = os.path.abspath(args.sole_textures_dir)
    LOGO_IMAGES_DIR = os.path.abspath(args.logo_textures_dir)

    if not os.path.exists(INPUT_DIR):
        raise FileNotFoundError(f"Input directory not found: {INPUT_DIR}")

    by_style = collect_pointclouds()
    if not by_style:
        raise RuntimeError(f"No .txt point clouds found under {INPUT_DIR}")
    print("Styles and seed counts:")
    for style, files in by_style.items():
        print(f"  {style}: {len(files)} seeds -> {TARGET_PER_STYLE} samples")

    image_list, sole_image_list, logo_image_list = load_texture_assets()
    variant_map = dict(VARIANTS)
    os.makedirs(OUTPUT_ROOT, exist_ok=True)

    for variant_name in args.variants:
        generate_variant(
            variant_name,
            variant_map[variant_name],
            by_style,
            image_list,
            sole_image_list,
            logo_image_list,
            args.seed,
            args.overwrite,
        )

    print("\nDiagnostic generation complete.")
    print(f"Output root: {OUTPUT_ROOT}")


if __name__ == "__main__":
    main()
