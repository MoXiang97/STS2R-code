import csv
import re
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
RESULTS_CSV = ROOT / "paper_results" / "table4_results.csv"
PROVENANCE_ROOT = ROOT / "paper_results" / "provenance"

VARIANT_NAMES = {
    "D01_Base1000": "Base",
    "D02_App1000": "Base + App",
    "D03_AppGeo1000": "Base + App + Geo",
    "D04_AppGeoPhys1000": "Base + App + Geo + Phys",
}


def load_reported_results():
    with RESULTS_CSV.open(newline="", encoding="utf-8") as handle:
        rows = list(csv.DictReader(handle))
    return {
        (row["synthetic_variant"], row["model"]): (
            float(row["synthetic_validation_iou_percent"]),
            float(row["real_test_iou_percent"]),
        )
        for row in rows
    }


def parse_summary(path):
    text = path.read_text(encoding="utf-8")
    val = re.search(r"\[Validation/full_space\] IoU:\s*([0-9.]+)", text)
    test = re.search(r"\[Test - Real/full_space\]\s+IoU:\s*([0-9.]+)", text)
    if not val or not test:
        raise ValueError(f"Could not parse IoU values from {path}")
    return round(float(val.group(1)) * 100, 2), round(float(test.group(1)) * 100, 2)


def main():
    reported = load_reported_results()
    observed = {}
    for run_dir in sorted(PROVENANCE_ROOT.iterdir()):
        if not run_dir.is_dir():
            continue
        match = re.fullmatch(r"(D0[1-4]_[A-Za-z0-9]+)_(PointNet2|PointNet|PointMLP)", run_dir.name)
        if not match:
            raise ValueError(f"Unexpected provenance directory: {run_dir.name}")
        variant_code, model = match.groups()
        if model == "PointNet2":
            model = "PointNet++"
        variant = VARIANT_NAMES[variant_code]
        observed[(variant, model)] = parse_summary(run_dir / "final_ablation_summary.txt")

    missing = sorted(set(reported) - set(observed))
    extra = sorted(set(observed) - set(reported))
    mismatches = [
        (key, reported[key], observed[key])
        for key in sorted(set(reported) & set(observed))
        if reported[key] != observed[key]
    ]
    if missing or extra or mismatches:
        if missing:
            print(f"Missing provenance: {missing}")
        if extra:
            print(f"Unexpected provenance: {extra}")
        for key, expected, actual in mismatches:
            print(f"Mismatch {key}: CSV={expected}, provenance={actual}")
        raise SystemExit(1)

    print(f"Verified {len(reported)} Table 4 entries against selected-run provenance.")


if __name__ == "__main__":
    main()
