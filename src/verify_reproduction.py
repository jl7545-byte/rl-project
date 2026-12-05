"""Verify that a complete experiment rerun matches the reference artifacts."""

import argparse
import gzip
import hashlib
import json
from pathlib import Path


DATA = (
    "summary.json", "episodes.csv.gz", "traces.json",
    "capacity_control.json", "capacity_control.csv", "support_audit.json",
    "deployment_comparison.json", "deployment_comparison.csv",
    "day_bootstrap.json", "timing_sensitivity.json", "reserve_value.json", "cost_sensitivity.json",
)
FIGURES = ("figures/cost_tradeoff.pdf", "figures/learning_curves.pdf", "figures/example_trace.pdf",
           "figures/reserve_value.pdf")


def _digest(path: Path) -> bytes:
    if path.suffix == ".json":
        data = json.loads(path.read_text(encoding="utf-8"))
        raw = json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    elif path.suffix == ".gz":
        raw = gzip.decompress(path.read_bytes())
    elif path.suffix == ".csv":
        # Git can check out text files with CRLF on Windows.
        raw = path.read_text(encoding="utf-8").encode("utf-8")
    else:
        raw = path.read_bytes()
    return hashlib.sha256(raw).digest()


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results"))
    parser.add_argument("--exact-figures", action="store_true", help="Also compare PDF bytes (same rendering stack).")
    args = parser.parse_args()
    if args.actual.resolve() == args.reference.resolve():
        parser.error("Use a separate output directory for the reproduction.")

    mismatches = []
    for name in DATA + FIGURES:
        reference, actual = args.reference / name, args.actual / name
        if not reference.is_file() or not actual.is_file():
            mismatches.append(f"{name}: missing file")
        elif name not in FIGURES or args.exact_figures:
            if _digest(reference) != _digest(actual):
                mismatches.append(f"{name}: content differs")
        elif not actual.read_bytes().startswith(b"%PDF-"):
            mismatches.append(f"{name}: rerun output is not a PDF")
    if mismatches:
        parser.exit(1, "\n".join(mismatches) + "\n")
    figures = "matched exactly" if args.exact_figures else "regenerated"
    print(f"Matched {len(DATA)} data artifacts; {len(FIGURES)} figure PDFs {figures}.")


if __name__ == "__main__":
    main()
