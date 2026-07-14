import argparse
import csv
import json
import os
import shutil
import sys
import time
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
from scipy.spatial import cKDTree
from tqdm import tqdm

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from modules.pc_io import load_pointcloud


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_INTERNAL_SYN_ROOT = PROJECT_ROOT / "outputs" / "Generated_ablation_data"
DEFAULT_OUTPUT_ROOT = PROJECT_ROOT / "outputs" / "LCC_Offline_Data"
DEFAULT_EXTERNAL_DATA_ROOT = PROJECT_ROOT / "external_data"


@dataclass(frozen=True)
class DatasetSpec:
    name: str
    domain: str
    internal_dir: str
    external_dir: str


@dataclass
class Config:
    data_root: Optional[Path]
    output_root: Path
    stage1_k: int
    feature_k: int
    chunk_size: int
    workers: int
    target_synthetic_recall: float
    calibration_subset: str
    label_col: int
    max_files_per_subset: int
    overwrite: bool
    clean_output: bool
    compressed_npz: bool
    calibrate_positive_only: bool
    force_recalibration: bool


def dataset_specs():
    return [
        DatasetSpec("01_Base", "synthetic", "outputs/Generated_ablation_data/01_Base", "01_Train_V-Base"),
        DatasetSpec("02_Geo", "synthetic", "outputs/Generated_ablation_data/02_Geo", "02_Train_V-Geo"),
        DatasetSpec("03_Phys", "synthetic", "outputs/Generated_ablation_data/03_Phys", "03_Train_V-Phys"),
        DatasetSpec("04_STS2R", "synthetic", "outputs/Generated_ablation_data/04_STS2R", "04_Train_STS2R-Simnew"),
        DatasetSpec("D01_Base1000", "synthetic", "outputs/Generated_diagnostic_1000/D01_Base1000", "D01_Base1000"),
        DatasetSpec("D02_App1000", "synthetic", "outputs/Generated_diagnostic_1000/D02_App1000", "D02_App1000"),
        DatasetSpec("D03_AppGeo1000", "synthetic", "outputs/Generated_diagnostic_1000/D03_AppGeo1000", "D03_AppGeo1000"),
        DatasetSpec("D04_AppGeoPhys1000", "synthetic", "outputs/Generated_diagnostic_1000/D04_AppGeoPhys1000", "D04_AppGeoPhys1000"),
        DatasetSpec("shoe_a", "real", "assets/Real_Data/Real_ShoeA", "Real_ShoeA"),
        DatasetSpec("shoe_b", "real", "assets/Real_Data/Real_ShoeB", "Real_ShoeB"),
        DatasetSpec("shoe_c", "real", "assets/Real_Data/Real_ShoeC", "Real_ShoeC"),
    ]


def has_pointcloud_files(path: Path) -> bool:
    return path.exists() and (any(path.glob("*.npy")) or any(path.glob("*.txt")))


def has_npy_files(path: Path) -> bool:
    return path.exists() and any(path.glob("*.npy"))


def npy_cache_candidates(parent: Path, folder_name: str) -> List[Path]:
    return [parent / f"{folder_name}_npy", parent / f"{folder_name}-npy"]


def resolve_input_dir(spec: DatasetSpec, data_root: Optional[Path]) -> Path:
    if data_root is not None:
        for candidate in npy_cache_candidates(data_root, spec.external_dir):
            if has_npy_files(candidate):
                return candidate
        candidate = data_root / spec.external_dir
        if has_pointcloud_files(candidate):
            return candidate

    internal = PROJECT_ROOT / spec.internal_dir
    if has_pointcloud_files(internal):
        return internal

    if DEFAULT_EXTERNAL_DATA_ROOT.exists():
        for candidate in npy_cache_candidates(DEFAULT_EXTERNAL_DATA_ROOT, spec.external_dir):
            if has_npy_files(candidate):
                return candidate
        external = DEFAULT_EXTERNAL_DATA_ROOT / spec.external_dir
        if has_pointcloud_files(external):
            return external

    return internal


def list_pointcloud_files(input_dir: Path, limit: int) -> List[Path]:
    by_stem = {}
    for path in sorted(input_dir.glob("*.txt")):
        by_stem[path.stem] = path
    for path in sorted(input_dir.glob("*.npy")):
        by_stem[path.stem] = path
    files = [by_stem[k] for k in sorted(by_stem)]
    if limit and limit > 0:
        files = files[:limit]
    return files


def compute_lcc_scores(xyz: np.ndarray, rgb: np.ndarray, k: int, chunk_size: int, workers: int) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0,), dtype=np.float32)

    k_eff = min(max(1, k), len(xyz))
    tree = cKDTree(xyz)
    rgb01 = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    scores = np.empty(len(xyz), dtype=np.float32)

    for start in range(0, len(xyz), chunk_size):
        end = min(start + chunk_size, len(xyz))
        _, idx = tree.query(xyz[start:end], k=k_eff, workers=workers)
        if k_eff == 1:
            idx = idx.reshape(-1, 1)
        neighbor_mean = rgb01[idx].mean(axis=1)
        scores[start:end] = np.linalg.norm(rgb01[start:end] - neighbor_mean, axis=1)

    return scores


def compute_lcc_scores_for_indices(
    xyz: np.ndarray,
    rgb: np.ndarray,
    query_indices: np.ndarray,
    k: int,
    chunk_size: int,
    workers: int,
) -> np.ndarray:
    if len(xyz) == 0 or len(query_indices) == 0:
        return np.zeros((0,), dtype=np.float32)

    k_eff = min(max(1, k), len(xyz))
    tree = cKDTree(xyz)
    rgb01 = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    scores = np.empty(len(query_indices), dtype=np.float32)

    for start in range(0, len(query_indices), chunk_size):
        end = min(start + chunk_size, len(query_indices))
        qidx = query_indices[start:end]
        _, idx = tree.query(xyz[qidx], k=k_eff, workers=workers)
        if k_eff == 1:
            idx = idx.reshape(-1, 1)
        neighbor_mean = rgb01[idx].mean(axis=1)
        scores[start:end] = np.linalg.norm(rgb01[qidx] - neighbor_mean, axis=1)

    return scores


def compute_candidate_features(xyz: np.ndarray, rgb: np.ndarray, labels: np.ndarray, k: int, workers: int) -> np.ndarray:
    if len(xyz) == 0:
        return np.zeros((0, 15), dtype=np.float32)

    local_xyz = xyz - xyz.mean(axis=0, keepdims=True)
    rgb_norm = np.clip(rgb.astype(np.float32) / 255.0, 0.0, 1.0)
    theta = (np.arctan2(local_xyz[:, 1], local_xyz[:, 0]) / np.pi).reshape(-1, 1)

    k_eff = min(max(3, k), len(xyz))
    tree = cKDTree(xyz)
    _, nn_idx = tree.query(xyz, k=k_eff, workers=workers)
    if k_eff == 1:
        nn_idx = nn_idx.reshape(-1, 1)

    neighbor_rgb = rgb_norm[nn_idx]
    color_var = np.var(neighbor_rgb, axis=1)

    normals = np.zeros((len(xyz), 3), dtype=np.float32)
    curvature = np.zeros((len(xyz), 1), dtype=np.float32)
    for i in range(len(xyz)):
        local = xyz[nn_idx[i]] - xyz[i]
        if len(local) >= 3:
            v1 = local[1]
            v2 = local[-1]
            normal = np.cross(v1, v2)
        else:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        norm = np.linalg.norm(normal)
        if norm > 1e-8:
            normal = normal / norm
        else:
            normal = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        normals[i] = normal.astype(np.float32)
        dist = np.linalg.norm(local, axis=1)
        mean_dist = float(np.mean(dist))
        if mean_dist > 1e-8:
            curvature[i, 0] = float(np.std(dist) / mean_dist)

    features = np.concatenate(
        [
            local_xyz.astype(np.float32),
            rgb_norm.astype(np.float32),
            theta.astype(np.float32),
            color_var.astype(np.float32),
            normals.astype(np.float32),
            curvature.astype(np.float32),
            labels.reshape(-1, 1).astype(np.float32),
        ],
        axis=1,
    )
    return features.astype(np.float32)


def load_raw_pointcloud(path: Path, label_col: int):
    data = load_pointcloud(str(path))
    if data is None:
        raise ValueError(f"Failed to load point cloud: {path}")
    if data.shape[1] <= label_col:
        raise ValueError(f"Expected label column {label_col}, got {data.shape[1]} columns: {path}")

    xyz = data[:, :3].astype(np.float32, copy=True)
    rgb = data[:, 3:6].astype(np.float32, copy=True)
    labels = np.clip(data[:, label_col].astype(np.int64, copy=True), 0, 1)
    return data, xyz, rgb, labels


def calibrate_threshold(cfg: Config, specs_by_name: Dict[str, DatasetSpec]) -> Tuple[float, dict]:
    spec = specs_by_name[cfg.calibration_subset]
    input_dir = resolve_input_dir(spec, cfg.data_root)
    files = list_pointcloud_files(input_dir, cfg.max_files_per_subset)
    if not files:
        raise FileNotFoundError(f"No calibration files found in {input_dir}")

    positive_scores = []
    file_rows = []

    print("\n=== Calibrating LCC threshold ===")
    print(f"Calibration subset : {spec.name}")
    print(f"Input directory    : {input_dir}")
    print(f"Target recall      : {cfg.target_synthetic_recall}")
    print(f"Files              : {len(files)}")
    if cfg.calibrate_positive_only:
        print("Calibration query  : positive-labeled points only (exactly the scores used by the threshold rule)")
    else:
        print("Calibration query  : all points, then retain positive-labeled scores")

    for path in tqdm(files, desc=f"Calibrate {spec.name}"):
        _, xyz, rgb, labels = load_raw_pointcloud(path, cfg.label_col)
        if cfg.calibrate_positive_only:
            pos_idx = np.flatnonzero(labels == 1)
            pos = compute_lcc_scores_for_indices(xyz, rgb, pos_idx, cfg.stage1_k, cfg.chunk_size, cfg.workers)
        else:
            scores = compute_lcc_scores(xyz, rgb, cfg.stage1_k, cfg.chunk_size, cfg.workers)
            pos = scores[labels == 1]
        if len(pos) > 0:
            positive_scores.append(pos)
        file_rows.append(
            {
                "subset": spec.name,
                "file": path.name,
                "raw_points": int(len(labels)),
                "positive_points": int(labels.sum()),
                "positive_lcc_count": int(len(pos)),
            }
        )
        if len(file_rows) == 1 or len(file_rows) % 25 == 0:
            save_calibration_progress(cfg.output_root, file_rows)

    if not positive_scores:
        raise RuntimeError(f"No positive labels found while calibrating from {input_dir}")

    all_pos = np.concatenate(positive_scores)
    q = max(0.0, min(1.0, 1.0 - cfg.target_synthetic_recall))
    threshold = float(np.quantile(all_pos, q))
    summary = {
        "calibration_subset": spec.name,
        "input_dir": str(input_dir),
        "files": len(files),
        "positive_score_count": int(len(all_pos)),
        "target_synthetic_recall": float(cfg.target_synthetic_recall),
        "threshold_rule": "quantile(positive_lcc_scores, 1 - target_synthetic_recall)",
        "selected_threshold": threshold,
        "positive_lcc_min": float(np.min(all_pos)),
        "positive_lcc_mean": float(np.mean(all_pos)),
        "positive_lcc_max": float(np.max(all_pos)),
    }
    save_calibration_progress(cfg.output_root, file_rows)
    return threshold, {"summary": summary, "rows": file_rows}


def save_calibration(output_root: Path, calibration: dict):
    cal_dir = output_root / "_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    with (cal_dir / "selected_threshold.json").open("w", encoding="utf-8") as f:
        json.dump(calibration["summary"], f, indent=2)
    with (cal_dir / "calibration_files.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "file", "raw_points", "positive_points", "positive_lcc_count"])
        writer.writeheader()
        writer.writerows(calibration["rows"])


def save_calibration_progress(output_root: Path, rows: List[dict]):
    cal_dir = output_root / "_calibration"
    cal_dir.mkdir(parents=True, exist_ok=True)
    progress_path = cal_dir / "calibration_progress.csv"
    with progress_path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["subset", "file", "raw_points", "positive_points", "positive_lcc_count"])
        writer.writeheader()
        writer.writerows(rows)


def load_existing_calibration(cfg: Config) -> Optional[Tuple[float, dict]]:
    threshold_path = cfg.output_root / "_calibration" / "selected_threshold.json"
    if cfg.force_recalibration or not threshold_path.exists():
        return None

    with threshold_path.open("r", encoding="utf-8") as f:
        summary = json.load(f)

    subset_ok = summary.get("calibration_subset") == cfg.calibration_subset
    recall_ok = abs(float(summary.get("target_synthetic_recall", -1.0)) - cfg.target_synthetic_recall) < 1e-12
    threshold = summary.get("selected_threshold")
    if not subset_ok or not recall_ok or threshold is None:
        print("\nExisting LCC calibration was found but does not match the current calibration settings.")
        print(f"Calibration file : {threshold_path}")
        print(f"Expected subset  : {cfg.calibration_subset}")
        print(f"Expected recall  : {cfg.target_synthetic_recall}")
        return None

    calibration = {"summary": summary, "rows": []}
    return float(threshold), calibration


def process_file(path: Path, spec: DatasetSpec, output_dir: Path, threshold: float, cfg: Config):
    file_start_time = time.time()
    data, xyz, rgb, labels = load_raw_pointcloud(path, cfg.label_col)
    scores = compute_lcc_scores(xyz, rgb, cfg.stage1_k, cfg.chunk_size, cfg.workers)
    keep = scores >= threshold
    orig_index = np.flatnonzero(keep).astype(np.int64)

    candidate_xyz = xyz[keep]
    candidate_rgb = rgb[keep]
    candidate_labels = labels[keep]
    candidate_scores = scores[keep]
    features = compute_candidate_features(candidate_xyz, candidate_rgb, candidate_labels, cfg.feature_k, cfg.workers)

    save_path = output_dir / f"{path.stem}.npz"
    save_fn = np.savez_compressed if cfg.compressed_npz else np.savez
    save_fn(
        save_path,
        features=features,
        xyz=candidate_xyz.astype(np.float32),
        rgb=candidate_rgb.astype(np.float32),
        label=candidate_labels.astype(np.int64),
        orig_index=orig_index,
        lcc_score=candidate_scores.astype(np.float32),
        raw_label=labels.astype(np.int64),
        raw_num_points=np.array(len(labels), dtype=np.int64),
        raw_positive_points=np.array(int(labels.sum()), dtype=np.int64),
        source_path=np.array(str(path)),
        sample_id=np.array(path.stem),
        subset=np.array(spec.name),
        domain=np.array(spec.domain),
        selected_threshold=np.array(threshold, dtype=np.float32),
        stage1_k=np.array(cfg.stage1_k, dtype=np.int64),
        feature_k=np.array(cfg.feature_k, dtype=np.int64),
        input_num_columns=np.array(data.shape[1], dtype=np.int64),
    )

    tp = int(candidate_labels.sum())
    raw_pos = int(labels.sum())
    elapsed_seconds = time.time() - file_start_time
    return {
        "domain": spec.domain,
        "subset": spec.name,
        "file": path.name,
        "elapsed_seconds": elapsed_seconds,
        "raw_points_per_second": float(len(labels) / max(elapsed_seconds, 1e-9)),
        "raw_points": int(len(labels)),
        "raw_positive_points": raw_pos,
        "candidate_points": int(len(candidate_labels)),
        "candidate_positive_points": tp,
        "candidate_ratio": float(len(candidate_labels) / max(len(labels), 1)),
        "candidate_positive_ratio": float(tp / max(len(candidate_labels), 1)),
        "stage1_recall_upper_bound": float(tp / max(raw_pos, 1)),
        "output_file": str(save_path),
    }


def write_summaries(
    output_root: Path,
    rows: List[dict],
    subset_timings: List[dict],
    cfg: Config,
    threshold: float,
    input_map: Dict[str, str],
    total_elapsed_seconds: float,
):
    per_sample = output_root / "lcc_offline_generation_summary.csv"
    if rows:
        with per_sample.open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    grouped = {}
    for row in rows:
        key = (row["domain"], row["subset"])
        grouped.setdefault(key, []).append(row)

    subset_rows = []
    for (domain, subset), items in sorted(grouped.items()):
        raw = sum(x["raw_points"] for x in items)
        raw_pos = sum(x["raw_positive_points"] for x in items)
        cand = sum(x["candidate_points"] for x in items)
        cand_pos = sum(x["candidate_positive_points"] for x in items)
        elapsed = sum(x["elapsed_seconds"] for x in items)
        subset_rows.append(
            {
                "domain": domain,
                "subset": subset,
                "files": len(items),
                "sum_file_elapsed_seconds": elapsed,
                "mean_file_elapsed_seconds": float(np.mean([x["elapsed_seconds"] for x in items])),
                "raw_points_per_second": raw / max(elapsed, 1e-9),
                "total_raw_points": raw,
                "total_raw_positive_points": raw_pos,
                "total_candidate_points": cand,
                "total_candidate_positive_points": cand_pos,
                "micro_candidate_ratio": cand / max(raw, 1),
                "micro_candidate_positive_ratio": cand_pos / max(cand, 1),
                "micro_stage1_recall_upper_bound": cand_pos / max(raw_pos, 1),
                "mean_candidate_ratio": float(np.mean([x["candidate_ratio"] for x in items])),
                "mean_stage1_recall_upper_bound": float(np.mean([x["stage1_recall_upper_bound"] for x in items])),
            }
        )

    if subset_rows:
        with (output_root / "lcc_offline_generation_summary_by_subset.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(subset_rows[0].keys()))
            writer.writeheader()
            writer.writerows(subset_rows)

    if subset_timings:
        with (output_root / "computation_cost_summary.csv").open("w", encoding="utf-8", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=list(subset_timings[0].keys()))
            writer.writeheader()
            writer.writerows(subset_timings)

    manifest = {
        "script": Path(__file__).name,
        "project_root": str(PROJECT_ROOT),
        "output_root": str(output_root),
        "input_map": input_map,
        "config": {k: str(v) if isinstance(v, Path) else v for k, v in asdict(cfg).items()},
        "selected_threshold": threshold,
        "total_elapsed_seconds": total_elapsed_seconds,
        "total_elapsed_minutes": total_elapsed_seconds / 60.0,
        "uses_roi_crop": False,
        "uses_checkpoint": False,
        "uses_top_m": False,
        "candidate_rule": "LCC score >= calibrated threshold",
        "calibration_query_mode": "positive_points_only" if cfg.calibrate_positive_only else "all_points",
        "calibration_equivalence_note": "The selected threshold is computed from positive-labeled LCC scores. The default all_points mode preserves the original calibration path.",
        "feature_format": "NPZ features [N, 15] = LocalXYZ(3), RGB(3), Theta(1), ColorVar(3), Normal(3), Curvature(1), Label(1)",
        "full_space_evaluation_fields": ["orig_index", "raw_label", "raw_num_points"],
    }
    with (output_root / "run_manifest.json").open("w", encoding="utf-8") as f:
        json.dump(manifest, f, indent=2)


def run(cfg: Config, subset_names: Optional[List[str]]):
    specs = dataset_specs()
    specs_by_name = {s.name: s for s in specs}
    if subset_names:
        missing = sorted(set(subset_names) - set(specs_by_name))
        if missing:
            raise ValueError(f"Unknown subsets: {missing}. Available: {sorted(specs_by_name)}")
        specs = [specs_by_name[name] for name in subset_names]

    if cfg.clean_output and cfg.output_root.exists():
        resolved = cfg.output_root.resolve()
        project = PROJECT_ROOT.resolve()
        if project not in resolved.parents and resolved != project:
            raise RuntimeError(f"Refusing to clean output outside project root: {resolved}")
        shutil.rmtree(cfg.output_root)
    cfg.output_root.mkdir(parents=True, exist_ok=True)

    print("Corrected LCC offline data generation")
    print(f"Project root : {PROJECT_ROOT}")
    print(f"Output root  : {cfg.output_root}")
    print(f"Data root    : {cfg.data_root if cfg.data_root else '(internal outputs first, external fallback if available)'}")
    print("Input policy : non-ROI point clouds; .npy caches are preferred over .txt when both exist.")
    print("               ROI filtering and trained candidate-generation checkpoints are not used.")
    print(f"KDTree workers: {cfg.workers}")
    if cfg.workers == -1:
        print("Warning      : workers=-1 uses all CPU threads and may be unstable on some Windows/SciPy systems.")
    print("Subsets      : " + ", ".join(s.name for s in specs))

    cached_calibration = load_existing_calibration(cfg)
    if cached_calibration is not None:
        threshold, calibration = cached_calibration
        print("\n=== Reusing existing LCC threshold ===")
        print(f"Calibration file : {cfg.output_root / '_calibration' / 'selected_threshold.json'}")
        print(f"Selected threshold: {threshold:.8f}")
    else:
        threshold, calibration = calibrate_threshold(cfg, specs_by_name)
        save_calibration(cfg.output_root, calibration)
    print(f"Selected LCC threshold: {threshold:.8f}")

    rows = []
    input_map = {}
    start_time = time.time()
    subset_timings = []
    for spec in specs:
        subset_start_time = time.time()
        input_dir = resolve_input_dir(spec, cfg.data_root)
        input_map[spec.name] = str(input_dir)
        files = list_pointcloud_files(input_dir, cfg.max_files_per_subset)
        output_dir = cfg.output_root / spec.name
        output_dir.mkdir(parents=True, exist_ok=True)

        print(f"\n=== Processing {spec.name} ({spec.domain}) ===")
        print(f"Input  : {input_dir}")
        print(f"Files  : {len(files)}")
        print(f"Output : {output_dir}")

        if not files:
            print(f"Warning: no .txt or .npy files found for {spec.name}.")
            subset_timings.append(
                {
                    "domain": spec.domain,
                    "subset": spec.name,
                    "input_dir": str(input_dir),
                    "files_seen": 0,
                    "files_processed": 0,
                    "files_skipped_existing": 0,
                    "raw_points": 0,
                    "candidate_points": 0,
                    "elapsed_seconds": time.time() - subset_start_time,
                    "mean_seconds_per_processed_file": 0.0,
                    "raw_points_per_second": 0.0,
                }
            )
            continue

        before_count = len(rows)
        skipped_existing = 0
        for path in tqdm(files, desc=f"LCC {spec.name}"):
            save_path = output_dir / f"{path.stem}.npz"
            if save_path.exists() and not cfg.overwrite:
                skipped_existing += 1
                continue
            rows.append(process_file(path, spec, output_dir, threshold, cfg))

        subset_new_rows = rows[before_count:]
        subset_elapsed = time.time() - subset_start_time
        subset_raw_points = sum(x["raw_points"] for x in subset_new_rows)
        subset_candidate_points = sum(x["candidate_points"] for x in subset_new_rows)
        processed = len(subset_new_rows)
        subset_timings.append(
            {
                "domain": spec.domain,
                "subset": spec.name,
                "input_dir": str(input_dir),
                "files_seen": len(files),
                "files_processed": processed,
                "files_skipped_existing": skipped_existing,
                "raw_points": subset_raw_points,
                "candidate_points": subset_candidate_points,
                "elapsed_seconds": subset_elapsed,
                "mean_seconds_per_processed_file": subset_elapsed / max(processed, 1),
                "raw_points_per_second": subset_raw_points / max(subset_elapsed, 1e-9),
            }
        )

    elapsed = time.time() - start_time
    write_summaries(cfg.output_root, rows, subset_timings, cfg, threshold, input_map, elapsed)
    print("\n=== Done ===")
    print(f"Elapsed seconds : {elapsed:.2f}")
    print(f"Output root     : {cfg.output_root}")
    print(f"Summary CSV     : {cfg.output_root / 'lcc_offline_generation_summary.csv'}")
    print(f"Subset summary  : {cfg.output_root / 'lcc_offline_generation_summary_by_subset.csv'}")
    print(f"Cost summary    : {cfg.output_root / 'computation_cost_summary.csv'}")
    print("Next step       : train/evaluate the baseline models with full-space mapping via orig_index.")


def parse_args():
    p = argparse.ArgumentParser(description="Generate deterministic LCC candidate data in the original point-cloud index space.")
    p.add_argument("--data-root", type=Path, default=None, help="Optional root containing external dataset folders, e.g. ALL_Train_Test_Data.")
    p.add_argument("--output-root", type=Path, default=DEFAULT_OUTPUT_ROOT, help="Output root for LCC offline NPZ files.")
    p.add_argument(
        "--lcc-k",
        "--stage1-k",
        dest="stage1_k",
        type=int,
        default=256,
        help="XYZ neighbor count for LCC scoring. --stage1-k is retained as a legacy alias.",
    )
    p.add_argument("--feature-k", type=int, default=16, help="Neighbor count for auxiliary geometric/color audit features.")
    p.add_argument("--chunk-size", type=int, default=20000, help="Chunk size for KD-tree queries.")
    p.add_argument("--workers", type=int, default=4, help="KD-tree query workers. Default 4 is the recommended stable setting for this pipeline.")
    p.add_argument("--target-synthetic-recall", type=float, default=0.98, help="Recall target used to calibrate the LCC threshold on synthetic positives.")
    p.add_argument("--calibration-subset", default="04_STS2R", help="Subset used for threshold calibration.")
    p.add_argument("--label-col", type=int, default=6, help="Zero-based label column index.")
    p.add_argument("--subsets", nargs="*", default=None, help="Optional subset names to process.")
    p.add_argument("--max-files-per-subset", type=int, default=0, help="Debug limit. 0 means all files.")
    p.add_argument("--overwrite", action="store_true", help="Regenerate existing NPZ files.")
    p.add_argument("--clean-output", action="store_true", help="Delete output root before running.")
    p.add_argument("--compressed-npz", action="store_true", help="Use compressed NPZ output.")
    p.add_argument(
        "--force-recalibration",
        action="store_true",
        help="Recompute the LCC threshold even when outputs/_calibration/selected_threshold.json exists.",
    )
    p.add_argument(
        "--calibrate-positive-only",
        action="store_true",
        help="Optional faster calibration: query only positive-labeled points. Default preserves the original all-points calibration path.",
    )
    args = p.parse_args()

    cfg = Config(
        data_root=args.data_root,
        output_root=args.output_root,
        stage1_k=args.stage1_k,
        feature_k=args.feature_k,
        chunk_size=args.chunk_size,
        workers=args.workers,
        target_synthetic_recall=args.target_synthetic_recall,
        calibration_subset=args.calibration_subset,
        label_col=args.label_col,
        max_files_per_subset=args.max_files_per_subset,
        overwrite=args.overwrite,
        clean_output=args.clean_output,
        compressed_npz=args.compressed_npz,
        calibrate_positive_only=args.calibrate_positive_only,
        force_recalibration=args.force_recalibration,
    )
    return cfg, args.subsets


if __name__ == "__main__":
    config, selected_subsets = parse_args()
    run(config, selected_subsets)
