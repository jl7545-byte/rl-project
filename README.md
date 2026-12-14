# rl-project

## Synthetic scenarios

`src/scenarios.py` generates 24-hour price and load traces. It draws a hidden
risk regime for each base day, then samples the alert and event independently
conditional on that regime. The alert is visible only in hours 16 and 17;
the realized price or load spike affects only hours 18 and 19. Under the
default configuration the theoretical spike probabilities with and without
an alert are about 47.9% and 15.8%, respectively. With no alert the
probability is `(0.30 × 0.20 × 0.70 + 0.70 × 0.80 × 0.10) /
(0.30 × 0.20 + 0.70 × 0.80) = 0.098 / 0.62`. These are theoretical
probabilities under the simulator, not estimates from household data.

- `train`: 1,200 base days (seed 101); `validation`: 300 (seed 202);
  `test`: 500 (seed 303). Use only validation to tune policies.
- `stress`: 200 separate base days (seed 404), with three paired versions
  per day. One keeps the standard setting, one increases the spike
  increments by 50%, and one reduces alert quality without changing the
  realized prices or loads. Report these comparisons separately from
  regular test results.

Use `generate_split("train")` or the corresponding split name. Pass only
`scenario.hours` to `BatteryEnv.reset()` and pass only the environment's
current observation to online policies. Keep the event label, variant and
IDs for offline analysis. Use independent seeds for policy training.

`scenario_manifest.json` freezes the default configuration, split membership
and hourly traces via per-split hashes. Verify the frozen data from the
project root:

```powershell
python -B -m src.scenarios --verify-manifest scenario_manifest.json
```

## Battery environment

`src/env.py` simulates one household over a fixed 24-hour episode. It uses
the Python standard library (Python 3.10+).

- Pass 24 `HourInput` records to `BatteryEnv.reset(day)`. Each record contains
  the price (currency/kWh), load (kWh for that hour), and alert available at
  the decision time. `NOT_APPLICABLE` is distinct from `NO_ALERT`.
- Choose from `env.feasible_actions()` and pass the action to `env.step()`.
  An action is a change in **stored** kWh: positive charges, negative
  discharges, and zero idles. Meter-side energy is calculated using the
  respective efficiencies. The environment rejects actions that exceed
  capacity or power limits, or would export to the grid.
- The default simulated battery is 6 kWh, starts at 3 kWh, has 2.5 kW
  charge and discharge power limits, and uses 95% efficiency in each
  direction. These assumptions are configurable.
- The utility bill is grid import times tariff. At the final step, the
  adjusted bill adds `(initial_soc - final_soc) * terminal_value_per_kwh`.
  This credits leftover energy and charges for a deficit; it is not a
  requirement to end at the initial SoC. Wear is a separate proxy
  proportional to stored-energy throughput. The default reward is the
  negative sum of the adjusted bill and wear cost. Any alert-based shaping
  is applied only by the training loop, never by the environment.
- The final step terminates with no next observation. `env.history` contains
  hourly accounting records, and `env.summary()` reports episode totals.
  The baseline without battery dispatch can use idle throughout.

## Controllers and SARSA ablation

The online baselines are idle, tariff-based dispatch, and tariff-based
dispatch with an alert-triggered reserve. The reserve rule uses only the
current observation and holds a minimum SoC during alerts at hours 16–17.
The offline perfect-foresight dynamic program sees the entire realized day.
It minimizes adjusted bill plus wear under the same action and transition
rules; it is a lower bound for that objective only, not a deployable policy.

The tabular on-policy agent bins the current price, load and battery
energy (0.5 kWh) and keeps hour and alert status as separate features.
The four groups cross accumulating traces (`lambda=0` or `0.6`) with
reserve shaping (off or on). The shaping cost is the configured charge
per missing kWh below the reserve target after dispatch in hours 16–17
with an alert. It is not a physical constraint or a utility charge.
Training subtracts the idle cost from the optimization cost to center
the signal, uses undiscounted returns, and bootstraps only on nonterminal
steps. Evaluation is greedy over feasible actions.

```powershell
python -B -m src.train --seed 11 --epochs 8 --output ablation-seed11.json
```

This command uses only the training and validation pools. It selects a
shared learning rate across the two unshaped groups, then a shared reserve
setting across the two shaped groups. The validation score gives equal
weight to mean operating cost on normal days and on spike days. The JSON
checkpoint records all four trained Q-tables, curves and selected rules.
`src.train.restore_policies()` loads the online policies for evaluation.
Use a new output file for each run. Formal test and stress results are
not produced by this command.

## Paired held-out experiments

```powershell
python -B -m src.evaluate --out results --jobs 5
python -B -m src.diagnose_support --results results
python -B -m src.day_bootstrap --results results
python -B -m src.reserve_value --out results
python -B -m src.cost_sensitivity --out results
python -m pip install -r requirements-figures.txt
python -B -m src.plot_results --results results
```

The evaluator verifies the frozen scenario manifest, then fits eight epochs
for seeds `11, 23, 37, 53, 71`, using only train and validation for fitting
and hyperparameter selection. Every method is replayed on the same 500
test days plus 200 stress base days with three paired versions each. A
completed fit is cached under `results/checkpoints/`; rerunning with the
same output directory resumes fitting. Use a new output directory to
retrain from scratch. Evaluation requires Python 3.10+ and no external
packages; plotting uses Matplotlib.

- **Main experiment:** the original 6 kWh battery, starting at 3 kWh.
- **Capacity sensitivity:** a 3.5 kWh battery starting at 1.5 kWh, with
  the same power limits, efficiencies, action set and exogenous traces.
  Models are retrained and rules retuned on train/validation only. This
  setting was selected after validation revealed no room to improve on
  the tariff rule at 6 kWh, before inspecting any held-out policy results.
  It is a diagnostic capacity/initial-charge comparison, not a pure
  capacity intervention or a replacement for the main experiment.

The primary outcomes are normal-day mean adjusted bill and spike-day mean
and 90th-percentile adjusted bill. For each seed compute differences on
the same days, as candidate minus reference (negative is cheaper). The
P90 contrast subtracts the two policies' P90s, not the P90 of daily
differences. Summaries give the mean and sample SD of the five seed
statistics; because test days are shared and fixed, that SD describes
training variability, not uncertainty over the day population. Stress
variants are compared to their own paired standard version by base-day
ID and not pooled with normal test results.

`results/summary.json` contains counts, seed-level metrics, contrasts and
training curves. `results/episodes.csv.gz` contains all per-day outcomes.
`results/traces.json` preserves a pre-specified example (the first
correctly alerted joint-spike day), and `results/figures/` contains the
paper-ready plots.
See [experiment findings](results/findings.md) for the numerical results
and limitations. `results/support_audit.json` records how often SARSA
idled at prices outside its training bins in the stronger-spike stress test.

### Capacity-only control

```powershell
python -B -m src.capacity_control
```

This follow-up replays the same held-out traces at 6 and 3.5 kWh, with
both batteries starting at 3 kWh. All other battery parameters, tariff
thresholds, and the 3.5 kWh reserve threshold are held fixed. This is a
post-hoc simulation control on already-used data, not a fresh holdout.
The three deterministic controllers do not train. It writes
`results/capacity_control.json` and `results/capacity_control.csv` without
replacing the original experiment outputs.

### Post-hoc price-support fallback

```powershell
python -B -m src.deployment
```

This follow-up loads the original checkpoints from `results/checkpoints/`
(generated by `python -B -m src.evaluate --out results --jobs 5`, or created
automatically inside a fresh directory by `python reproduce.py`).
It does not refit SARSA. On each decision it uses the original policy
when the current price bin appears in the original training pool, and
the tariff rule for that hour otherwise. It does not look ahead or relax
physical feasibility. It detects unsupported **bins**, not every new
numeric price inside an already supported bin.

The intervention was proposed after inspecting the original stress
results. A separate seed (505) generates 500 new base days, each with a
standard and a stress version, frozen in `deployment_manifest.json`
before the new evaluation. Only the price-bearing spikes change, from
$0.60/kWh to $0.75/kWh; loads and alerts stay fixed. The original
SARSA and wrapped policies are compared on the same day and seed.
Read `results/deployment_comparison.json` for paired summaries and
`results/deployment_comparison.csv` for per-day outcomes. Zero actions
with no feasible discharge are counted separately from avoidable idle
decisions. Do not mix this extension into the original 2×2 ablation.

### Cross-day uncertainty and timing check

`python -B -m src.day_bootstrap` computes 10,000 paired percentile
bootstrap resamples for the deterministic reserve rule on the regular
test days. The two policy bills always travel together within a draw.
`results/day_bootstrap.json` includes the all-day, normal, spike and
per-event outcomes. Figure 1 uses day intervals for the rule and
seed-to-seed standard deviations for SARSA.

`python -B -m src.timing_sensitivity` checks `timing_manifest.json` and
replays the rules and oracle on 500 independent base days. It compares
18--19 with 19--20 for the same shocks and includes a 50/50 onset draw.
This post-hoc check does not retune policies or change the original test.

### When is a reserve worth holding?

```powershell
python -B -m src.reserve_value
python -B -m src.plot_results --reserve-only
```

The post-hoc grid replays the fixed rules on 1,500 new base days from
seed 707, with the original 18–19 spike window and original spike mix.
Six capacities (3.5–6 kWh, by 0.5 kWh) start at 3 kWh. At each capacity,
all five signal levels issue alerts with the same 38% marginal probability
under the generator. Their high-/low-risk alert probabilities are
0.38/0.38 (random), 0.52/0.32, 0.66/0.26, 0.80/0.20 (original),
and 0.94/0.14. For each trace we evaluate the reserve rule with the
alert forced on, then weight the resulting gain by the alert probability
in that trace's latent regime. Without an alert the two rules are
identical. This averages out alert draws without exposing risk or future
prices to the rules. None of the policies is retuned or retrained.

[`reserve_value_manifest.json`](reserve_value_manifest.json) fixes the
grid, data and simulation effect band. [`results/reserve_value.json`](results/reserve_value.json)
reports savings in operating cost (including the wear proxy), savings
in adjusted bill, incremental operating savings over a random alert, and
the tariff-to-oracle cost gap. Intervals use the same 10,000 paired
whole-day bootstrap draws for every contrast and are pointwise, not
simultaneous. In the [condition map](results/figures/reserve_value.pdf),
intervals wholly above +$0.01/day, below −$0.01/day, or within that band
are labeled `>1¢ benefit`, `>1¢ cost`, or `Within ±1¢`, respectively;
remaining cells are inconclusive. The band was set before the grid
evaluation to describe effects in this simulator. It is not a
break-even or adoption threshold. The map only classifies tested cells.

The [supplement](report/supplement.pdf) includes the nine-setting accounting
sensitivity (Appendix A), the proof and numerical verification of Proposition 1
(Appendix B), 50-epoch SARSA and 20-epoch Double DQN learning curves and
matched-initial-SoC RL controls (Appendix C), and the complete MDP/hyperparameter
specification (Appendix D).

### Theoretical verification, 50-epoch SARSA convergence, and Continuous Double DQN

```powershell
python -B -m src.reserve_theory --out results
python -B -m src.sarsa_convergence --out results --jobs 5
python -B -m src.dqn --out results --jobs 5 --epochs 20 --save-checkpoints
python -B -m src.capacity_control_rl --out results --jobs 5
```

- `src/reserve_theory.py` verifies Proposition 1's exact single-day identity
  (max error <= 2.0e-15 over 9,000 trajectories), breakeven posterior
  thresholds `p_0*(C)` and `p_1c*(C)`, and linear Value-of-Information
  predictions (`results/reserve_theory.json`).
- `src/sarsa_convergence.py` extends the five-seed 2×2 tabular SARSA ablation to
  50 epochs with validation-only selection (`results/sarsa_convergence.json`).
- `src/dqn.py` trains five seeds of Continuous-Feature Masked Double DQN
  (requires PyTorch; see `requirements-dqn.txt`) across both battery settings and
  evaluates on regular test, paired stress, and the frozen 500-day OOD $0.75/kWh
  deployment pool without any fallback wrapper (`results/dqn_results.json`).
- `src/capacity_control_rl.py` compares 50-epoch SARSA and 20-epoch Double DQN at
  matched initial energy `s0 = 3.0 kWh` (`results/capacity_control_rl.json`).

Run all 43 unit tests from the project root (3 PyTorch tests run when `torch` is
installed and skip cleanly in stdlib-only environments):

```powershell
python -B -m unittest discover -s tests -v
```

## Final report and clean reproduction

[Five-page ICML report](report/paper.pdf) · [Standalone Supplement (Appendices A--D)](report/supplement.pdf) ·
[Combined report and appendix](report/paper_with_appendix.pdf) · [LaTeX source](report/paper.tex)

The main report (within the 5-page limit excluding references, team member
contributions, and the AI usage statement) and Appendices A--D can be read
separately or in the combined PDF.

From the repository root, run one command with Python 3.10+ and network
access to install figure dependencies (`matplotlib>=3.10`, plus `torch>=2.0`
when `--with-dqn` is enabled):

```text
python reproduce.py
python reproduce.py --with-dqn   # also reproduces PyTorch Double DQN & capacity-only RL
```

The script creates a fresh virtual environment and results directory,
runs unit tests, verifies manifests, and reruns the full experimental suite
from scratch: the 8-epoch SARSA 2×2 ablation (ten seed-by-capacity blocks),
capacity-only rule control, support audit, post-hoc fallback deployment check,
paired test-day bootstrap, timing sensitivity, reserve-value grid, Proposition 1
verification (`src.reserve_theory`), nine-setting cost accounting sensitivity,
and 50-epoch SARSA convergence (`src.sarsa_convergence`). With `--with-dqn`, it
also installs `requirements-dqn.txt`, runs the PyTorch unit tests, retrains
five-seed Continuous Double DQN (`src.dqn`) and matched-initial-SoC RL controls
(`src.capacity_control_rl`), and plots all six PDF figures (otherwise the four
stdlib figures). It prints the output path (or use `--out <new-directory>`),
aborts if any stage fails, and never overwrites `results/`.

The verifier (`src/verify_reproduction.py`) checks canonical SHA-256 digests
against `results/` for all **14 pure-Python data artifacts** (exact byte/value
match across platforms) and confirms all regenerated PDFs. With `--with-dqn`,
it verifies all **16 data artifacts** and **6 figure PDFs**: the two PyTorch
artifacts (`dqn_results.json`, `capacity_control_rl.json`) match bit-for-bit on
the same CPU/PyTorch stack and fall back to tight numeric tolerance (`±0.015`)
across differing OS/BLAS backends (pass `--exact-dqn` to enforce exact SHA-256
for PyTorch JSONs as well, and `--exact-figures` to compare PDF bytes on an
identical Matplotlib rendering stack). The four scenario manifests are kept in
the repository and verified, never overwritten.

To recompile the PDFs from LaTeX (`report/authors.tex` already contains the
author metadata and contribution statement), download the pinned ICML 2026 style
and compile with Tectonic (or `latexmk -pdf paper.tex` from `report/`):

```powershell
python -B report/fetch_style.py
Push-Location report
tectonic paper.tex
tectonic supplement.tex
tectonic paper_with_appendix.tex
Pop-Location
```

If the Python downloader cannot reach ICML, download the
[official archive](https://media.icml.cc/Conferences/ICML2026/Styles/icml2026.zip)
and supply it via `python -B report/fetch_style.py --archive <path>`.
For submission, upload the report and project code as required by the
course. Do not include the two reference PDFs.