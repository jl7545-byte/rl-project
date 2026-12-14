# Held-out battery dispatch results

The original setting and the smaller-battery sensitivity each use five
training seeds, 500 regular test days, and 200 separate stress base days
with three variants per base day. The regular test includes 370 normal
and 130 spike days; the stress split includes 50 spike base days. All
cost differences below are candidate minus ordinary tariff rule unless
otherwise specified. Costs refer to the end-of-day SoC-adjusted bill,
unless identified as operating costs (which also include wear).

## What reserve control gained

- **6 kWh:** On regular spike days, the ordinary tariff rule's mean
  operating cost was within $0.0022/day of the perfect-foresight bound.
  The alert-triggered reserve rule changed neither the normal-day nor
  spike-day bill. All four SARSA groups were more expensive than the
  ordinary tariff rule on average on normal and spike days. This is a
  near-ceiling result for the baseline, not evidence that the reserve
  mechanism is generally ineffective.
- **3.5 kWh sensitivity:** The reserve rule decreased the mean spike-day
  adjusted bill by **$0.1688/day** and spike-day P90 by **$0.4253/day**,
  with **$0.0039/day** higher cost on normal days and **$0.0151/day** on
  false-alarm days. It saved $0.2310/day on correctly alerted spikes and
  nothing on missed alerts. The reduction in mean spike-day operating
  cost captured about 73% of the gap between the tariff rule and the
  perfect-foresight bound. The oracle minimizes operating cost, not bill
  P90.
- **SARSA with λ=0.6:** In the smaller-battery setting, adding reserve
  shaping decreased spike-day mean bill by $0.0728/day
  (seed SD $0.0751) and P90 by $0.2199/day (SD $0.1768) versus the
  matching unshaped policy, with $0.0073/day higher normal bill
  (SD $0.0190). The shaped policy beat ordinary tariff on spike mean
  by $0.1203/day (SD $0.0380) but did not beat the reserve rule on this
  cohort. These seed SDs measure variability on fixed test days, not
  sampling uncertainty or statistical significance.

## When it failed

- In smaller-battery paired stress days, weakening the alerts shrank
  the reserve rule's mean savings from $0.1770 to $0.1323 per spike day.
  Increasing spike increments by 50% instead increased its mean savings
  to $0.2668/day. In that stronger-spike variant, all four SARSA groups
  cost more than the ordinary tariff rule on average.
- The strong price or joint spikes were $0.75/kWh; training prices never
  exceeded $0.60/kWh. The tabular state put the new price in a bin absent
  from training. All 1,280 spike-hour decisions for these price-bearing
  days **per battery setting** (32 days × 2 hours × 4 SARSA groups × 5
  seeds) were out of training price support and took the zero-action
  fallback. This is a directly observed failure mode; it is not proof
  that other representation or training choices would be robust.

## Capacity-only follow-up

The original sensitivity changes initial SoC as well as capacity. In a
separate post-hoc control using the same held-out traces, both batteries
start at 3 kWh and both rules use identical thresholds in both capacity
arms. The reserve rule still reduces the 3.5 kWh battery's regular
spike-day mean adjusted bill by **$0.1688/day** and P90 by **$0.4253/day**,
with **$0.0039/day** higher cost on normal days. The corresponding
differences for 6 kWh are zero. On correctly alerted spikes, the smaller
battery kept an additional 2.021 kWh before the spike under the reserve
rule, versus 0.021 kWh for the larger battery. Both batteries reached
their respective capacities before the alert window under the rules.
The reserve effect therefore persists under matched initial energy in
this simulator. This is a fixed-policy follow-up, not a new holdout or
an additional claim about SARSA.

## Post-hoc deployment safeguard on a fresh stress pool

After observing the original failures, we added a per-hour fallback to
the tariff rule for price bins absent from training. We did not retrain
or change the original SARSA checkpoints. Before evaluating the change,
we froze 500 new base days from seed 505; their paired stress versions
increased price-bearing spikes to $0.75/kWh without changing load or
alerts. 84 stress days per seed contained that price. This extension
is separate from the original 2×2 ablation.

- Across both batteries, four SARSA groups and five seeds, the original
  policies idled at all **6,720** unsupported-price decisions. The
  fallback discharged at **6,070** decisions (**90.3%**). Every remaining
  idle decision had no physically feasible discharge for the hybrid's
  actual battery state. Supported-only versions had no triggers and
  produced identical trajectories to the original SARSA policies.
- On the affected days, mean adjusted bills fell relative to the
  original SARSA in all eight battery/group combinations, by
  **$0.73–$1.58/day**, depending on the combination. For the
  λ=0.6 reserve-shaped group, the reduction was $1.5785/day at 6 kWh
  (seed SD $0.0794) and $1.3090/day at 3.5 kWh (SD $0.1974).
- This is not a universal improvement over using the tariff rule all
  day: the same shaped hybrid was $0.2344/day more expensive than
  tariff at 6 kWh and $0.4996/day cheaper at 3.5 kWh. The guard corrects
  the unsupported-price decision, not the SARSA decisions that set up
  its battery state before that hour. It does not detect novel prices
  within a supported bin or shifts in load alone.

## Day-level uncertainty and timing sensitivity

The original small-battery reserve rule saved **$0.0410/day** across all
500 regular test days (95% paired test-day bootstrap interval
$0.0301–$0.0527), or **0.86%** of the tariff rule's average adjusted
bill (0.64–1.10%). The spike-day mean and P90 savings were $0.1688
($0.1352–$0.2037) and $0.4253 ($0.0878–$0.4275), respectively.
For price-only, load-only, and joint spikes, the mean savings were
$0.2519, effectively $0, and $0.3087/day, respectively. These intervals
resample matched days, not seeds, and describe this synthetic generator.

On 500 independently frozen timing-check days, with initial energy and
rule thresholds matched, delaying the same two-hour spikes from
18–19 to 19–20 reduced the small-battery reserve rule's mean spike-day
savings from $0.1558 to $0.1446/day. Randomizing between these onsets
yielded $0.0376/day in all-day mean savings. The 6 kWh tariff rule's
mean spike-day gap to the oracle rose from $0.0061 to $0.1678/day after
the delay, so the apparent optimality of the rule depends on timing.
This limited post-hoc check does not establish robustness to arbitrary
timing and does not evaluate retrained SARSA.

## When is holding a reserve worth it?

On 1,500 new base days under the original timing, the fixed reserve and
tariff rules were compared at six capacities and five signal qualities.
All capacities started at 3 kWh, and all signals shared a 38% marginal
alert rate. Here positive values are savings: tariff operating cost
minus reserve operating cost, including the wear proxy.

- At 3.5 kWh, random alerts alone saved **2.34 cents/day** (95% CI
  2.04–2.67). The original signal saved **4.33 cents/day** (3.77–4.92),
  an incremental **1.98 cents/day** (1.68–2.30) over the random signal.
  The original signal saved 4.24 cents/day in adjusted bill (3.68–4.84).
- At 4.5 kWh, only the original and the strongest signal cleared the
  one-cent/day threshold with their full intervals; the middle signal
  (21.4-point spike risk gap) was inconclusive. The two least informative
  signals were within the near-zero band.
- At 5–6 kWh, every interval was within ±1 cent/day. At 5 kWh all five
  estimates were slightly negative. The tariff-to-oracle gap was
  3.67 and 3.59 cents/day at 5 and 5.5 kWh, respectively, versus
  0.10 cent/day at 6 kWh. Little improvement from the fixed rule does
  not always mean little room to improve.

The map has 12 cells with intervals entirely above +1 cent/day, 17
within ±1 cent/day, and one inconclusive cell. None has an interval
entirely below −1 cent/day. These are pointwise intervals and the band
describes effects in the simulator, not economic viability in deployment.

Repricing the same trajectories under nine accounting assumptions
preserved the 3.5 kWh original-alert savings (3.81–4.84 cents/day) and
the within-band effects at 5–6 kWh. At 4.5 kWh the original alert only
cleared the band in five settings, so the apparent transition depends
on accounting. See the [cost-accounting supplement](../report/cost_sensitivity.md).

## Proposition 1 verification, 50-epoch SARSA, and Continuous Double DQN

- **Exact accounting decomposition (`reserve_theory.json`):** Across all 9,000
  trajectories (1,500 frozen base days × 6 capacities), Proposition 1's exact
  single-day operating-cost identity holds to max error `2.0e-15` with zero
  negative-stranding days, and predicts all 30 empirical grid cells within
  `0.155` cents/day. Closed-form breakeven posteriors are `p0* = 4.1%` (3.5 kWh),
  `6.4%` (4.0 kWh), `11.9%` (4.5 kWh; `p1c* = 40.0%` bisects the 41.3% middle
  signal), and `82.6%` (5.0 kWh, where `g_S = $0.0023` drops below
  `c_0 = $0.0111`).
- **50-epoch tabular SARSA convergence (`sarsa_convergence.json`):** Extending
  the 5-seed ablation from 8 to 50 epochs shows 8-epoch tabular SARSA was
  under-trained. At 3.5 kWh and 50 epochs, both shaped SARSA arms beat the
  fixed 3.5 kWh reserve rule (`-$0.1688/day`) on spike-day mean adjusted bill:
  `λ=0` shaped SARSA achieves `-$0.1994 ± $0.029/day` (`+$0.0044 ± $0.005/day`
  normal, all-day operating cost `$4.8282` vs `$4.8347/day`), and `λ=0.6` shaped
  SARSA achieves `-$0.1921 ± $0.031/day`. Yet all arms still idle on 100%
  (`320/320` per arm) of unseen `$0.75/kWh` strong-spike decisions.
- **Continuous-Feature Masked Double DQN (`dqn_results.json`):** Training five
  seeds of a 31-dim continuous-feature Double DQN (20 epochs, no fallback
  wrapper) matches the exact offline DP oracle on 500/500 test days at 3.5 kWh
  for `dqn_reserve_on` (`-$0.2313 ± $0.000/day` spikes, `$0.0000/day` normal,
  all-day operating cost `$4.8165` vs oracle `$4.8165`) and within `$0.0006/day`
  for `dqn_reserve_off`, by discovering the zero-stranding `3.0 kWh` reserve
  target omitted by the rule grid `{1.5, 2.5, 3.5}`. On the frozen 500-day OOD
  `$0.75/kWh` deployment pool, both DQN arms discharge at **840/840 (100.0%)**
  of triggered decisions at both capacities (`dqn_reserve_on`: `-$0.5954 ± $0.000/day`
  vs tariff at 3.5 kWh and `-$0.0098 ± $0.015/day` at 6 kWh; `dqn_reserve_off`:
  `-$0.5945 ± $0.002/day` at 3.5 kWh and `-$0.0153 ± $0.014/day` at 6 kWh).
- **Matched initial-SoC RL control (`capacity_control_rl.json`):** Fixing
  `s0 = 3.0 kWh` at both 3.5 kWh and 6.0 kWh preserves every RL result: at
  3.5 kWh (`s0 = 3.0`), 50-epoch `λ=0` shaped SARSA saves `$0.2161 ± $0.022/day`
  on spikes (`λ=0.6` shaped: `$0.2007 ± $0.025/day`), and both Double DQN arms
  match the exact oracle across all five seeds (`-$0.2313 ± $0.000/day` spikes,
  `$0.0000/day` normal, `-$0.3762 ± $0.000/day` on `$0.75/kWh` strong spikes).

All results are from synthetic conditions and do not estimate real-world dollar savings.

Sources: [summary](summary.json), [per-day outcomes](episodes.csv.gz),
[support audit](support_audit.json), [cost trade-off figure](figures/cost_tradeoff.pdf),
[capacity-only results](capacity_control.json) with [per-day outcomes](capacity_control.csv),
[deployment results](deployment_comparison.json) with [per-day outcomes](deployment_comparison.csv),
[bootstrap intervals](day_bootstrap.json), [timing sensitivity](timing_sensitivity.json),
[reserve-value results](reserve_value.json) with [condition map](figures/reserve_value.pdf),
[Proposition 1 verification](reserve_theory.json), [50-epoch SARSA convergence](sarsa_convergence.json),
[Continuous Double DQN](dqn_results.json), [matched-SoC RL control](capacity_control_rl.json),
and [convergence & OOD figure](figures/convergence_and_ood.pdf).
