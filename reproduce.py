"""Rebuild all reported results in a fresh Python environment and compare them."""

import argparse
import os
from pathlib import Path
import subprocess
from tempfile import TemporaryDirectory, mkdtemp
import venv


ROOT = Path(__file__).resolve().parent


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, help="New or empty results directory; default: a new temporary directory.")
    parser.add_argument("--jobs", type=int, default=min(5, os.cpu_count() or 1))
    parser.add_argument("--exact-figures", action="store_true", help="Require byte-identical PDFs.")
    parser.add_argument("--with-dqn", action="store_true", help="Also rerun PyTorch DQN and capacity-only RL studies.")
    args = parser.parse_args()
    if args.jobs < 1:
        parser.error("--jobs must be positive.")
    output = args.out.resolve() if args.out else Path(mkdtemp(prefix="rl-reproduction-results-")).resolve()
    if output.exists() and (not output.is_dir() or any(output.iterdir())):
        parser.error("--out must be a new or empty directory.")

    print(f"Fresh reproduction output: {output}", flush=True)
    with TemporaryDirectory(prefix="rl-reproduction-env-") as work:
        environment = Path(work) / "venv"
        venv.EnvBuilder(with_pip=True).create(environment)
        python = environment / ("Scripts/python.exe" if os.name == "nt" else "bin/python")

        def run(*command: str) -> None:
            print(f"> python -E {' '.join(command)}", flush=True)
            subprocess.run([str(python), "-E", *command], cwd=ROOT, check=True)

        run("-B", "-m", "unittest", "discover", "-s", "tests")
        run("-B", "-m", "src.scenarios", "--verify-manifest", "scenario_manifest.json")
        run("-B", "-m", "src.evaluate", "--out", str(output), "--jobs", str(args.jobs))
        run("-B", "-m", "src.capacity_control", "--out", str(output))
        run("-B", "-m", "src.diagnose_support", "--results", str(output))
        run("-B", "-m", "src.deployment", "--results", str(output))
        run("-B", "-m", "src.day_bootstrap", "--results", str(output))
        run("-B", "-m", "src.timing_sensitivity", "--out", str(output))
        run("-B", "-m", "src.reserve_value", "--out", str(output))
        run("-B", "-m", "src.reserve_theory", "--out", str(output))
        run("-B", "-m", "src.cost_sensitivity", "--out", str(output))
        run("-B", "-m", "src.sarsa_convergence", "--out", str(output), "--jobs", str(args.jobs))
        if args.with_dqn:
            run("-m", "pip", "install", "-r", "requirements-dqn.txt")
            run("-B", "-m", "unittest", "discover", "-s", "tests", "-p", "test_extensions.py")
            run("-B", "-m", "src.dqn", "--out", str(output), "--jobs", str(args.jobs))
            run("-B", "-m", "src.capacity_control_rl", "--out", str(output), "--jobs", str(args.jobs))
        run("-m", "pip", "install", "-r", "requirements-figures.txt")
        run("-B", "-m", "src.plot_results", "--results", str(output))
        flags = list(("--exact-figures",) if args.exact_figures else ())
        if args.with_dqn:
            flags.append("--with-dqn")
        run("-B", "-m", "src.verify_reproduction", str(output), *flags)


if __name__ == "__main__":
    main()
