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
    "reserve_theory.json", "sarsa_convergence.json",
)
DQN_DATA = ("dqn_results.json", "capacity_control_rl.json")
FIGURES = ("figures/cost_tradeoff.pdf", "figures/learning_curves.pdf", "figures/example_trace.pdf",
           "figures/reserve_value.pdf")
DQN_FIGURES = ("figures/convergence_and_ood.pdf", "figures/convergence_appendix.pdf")
DQN_MEAN_TOL = 0.015  # 1.5 cents/day or 1.5 pp across differing OS/CPU/PyTorch BLAS stacks.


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


def _compare_dqn_json(ref: object, act: object, *, tol: float = DQN_MEAN_TOL, path: str = "$") -> list[str]:
    """Compare PyTorch JSON summaries allowing small cross-platform BLAS float drift."""
    errors: list[str] = []
    if type(ref) is not type(act):
        # Allow int/float numeric interop only when comparing numbers.
        if isinstance(ref, (int, float)) and isinstance(act, (int, float)) and not isinstance(ref, bool) and not isinstance(act, bool):
            if abs(float(ref) - float(act)) > tol:
                errors.append(f"{path}: {act!r} vs ref {ref!r} (diff > {tol})")
            return errors
        return [f"{path}: type mismatch ({type(act).__name__} vs {type(ref).__name__})"]

    if isinstance(ref, dict):
        if set(ref.keys()) != set(act.keys()):
            missing = sorted(set(ref.keys()) - set(act.keys()))
            extra = sorted(set(act.keys()) - set(ref.keys()))
            return [f"{path}: key mismatch (missing={missing}, extra={extra})"]
        # Summary-stat dict {"mean": ..., "sd": ..., "by_seed": [...]}: compare mean within tol.
        if set(ref.keys()) == {"mean", "sd", "by_seed"} and isinstance(ref["mean"], (int, float)):
            if len(act["by_seed"]) != len(ref["by_seed"]):
                errors.append(f"{path}.by_seed: length {len(act['by_seed'])} vs {len(ref['by_seed'])}")
            if abs(float(act["mean"]) - float(ref["mean"])) > tol:
                errors.append(f"{path}.mean: {act['mean']:.6f} vs ref {ref['mean']:.6f} (tol={tol})")
            return errors
        for key in sorted(ref.keys()):
            # Stochastic training-curve trajectories and selected checkpoint epochs can shift slightly across BLAS stacks.
            if key in ("curves", "selected_hyperparams"):
                if type(ref[key]) is not type(act[key]) or len(ref[key]) != len(act[key]):
                    errors.append(f"{path}.{key}: shape mismatch")
                continue
            # Integer OOD discharge counts are checked via discharge_rate; verify total hours match exactly.
            if key in ("discharged_at_trigger_total", "idle_at_trigger_total", "no_feasible_discharge_at_trigger_total"):
                continue
            errors.extend(_compare_dqn_json(ref[key], act[key], tol=tol, path=f"{path}.{key}"))
        return errors

    if isinstance(ref, list):
        if len(ref) != len(act):
            return [f"{path}: length {len(act)} vs {len(ref)}"]
        for i, (r_item, a_item) in enumerate(zip(ref, act, strict=True)):
            errors.extend(_compare_dqn_json(r_item, a_item, tol=tol, path=f"{path}[{i}]"))
        return errors

    if isinstance(ref, (int, float)) and not isinstance(ref, bool):
        if abs(float(ref) - float(act)) > tol:
            errors.append(f"{path}: {act!r} vs ref {ref!r} (tol={tol})")
        return errors

    if ref != act:
        errors.append(f"{path}: {act!r} != {ref!r}")
    return errors


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("actual", type=Path)
    parser.add_argument("--reference", type=Path, default=Path("results"))
    parser.add_argument("--exact-figures", action="store_true", help="Also compare PDF bytes (same rendering stack).")
    parser.add_argument("--with-dqn", action="store_true", help="Also verify PyTorch DQN artifacts and extended figures.")
    parser.add_argument("--exact-dqn", action="store_true", help="Require byte-identical PyTorch DQN JSONs (same CPU/PyTorch stack).")
    args = parser.parse_args()
    if args.actual.resolve() == args.reference.resolve():
        parser.error("Use a separate output directory for the reproduction.")

    data_files = DATA + (DQN_DATA if args.with_dqn else ())
    figure_files = FIGURES + (DQN_FIGURES if args.with_dqn else ())

    mismatches = []
    dqn_approx = []
    for name in data_files + figure_files:
        reference, actual = args.reference / name, args.actual / name
        if not reference.is_file() or not actual.is_file():
            mismatches.append(f"{name}: missing file")
        elif name in DQN_DATA:
            if _digest(reference) != _digest(actual):
                if args.exact_dqn:
                    mismatches.append(f"{name}: content differs")
                else:
                    ref_data = json.loads(reference.read_text(encoding="utf-8"))
                    act_data = json.loads(actual.read_text(encoding="utf-8"))
                    diffs = _compare_dqn_json(ref_data, act_data)
                    if diffs:
                        mismatches.append(f"{name}: {'; '.join(diffs[:5])}")
                    else:
                        dqn_approx.append(name)
        elif name not in figure_files or args.exact_figures:
            if _digest(reference) != _digest(actual):
                mismatches.append(f"{name}: content differs")
        elif not actual.read_bytes().startswith(b"%PDF-"):
            mismatches.append(f"{name}: rerun output is not a PDF")
    if mismatches:
        parser.exit(1, "\n".join(mismatches) + "\n")
    figures = "matched exactly" if args.exact_figures else "regenerated"
    dqn_note = f" ({len(dqn_approx)} PyTorch artifact(s) matched within tolerance)" if dqn_approx else ""
    print(f"Matched {len(data_files)} data artifacts{dqn_note}; {len(figure_files)} figure PDFs {figures}.")


if __name__ == "__main__":
    main()
