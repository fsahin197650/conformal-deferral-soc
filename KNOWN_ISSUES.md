# Known Issues

## 1. A2 Positional Split — Threat-First Ordering (RESOLVED in v1.0.1)

**File:** `scripts/A2_real_scores.py:264-265`
**Code:** `cal = df.iloc[:n//2]`, `test = df.iloc[n//2:]`

**Bug:** Input from `E8_cross_dataset.py:526` (via `stratified_subsample`) concatenates
threats before benign alerts. The positional split therefore assigned ALL threats to the
calibration half and ZERO threats to the test half. For LR/CIC-IDS2017-holdout (25,000 rows,
4,916 threat, 20,084 benign): `cal = iloc[:12500]` → 4,916 threat + 7,584 benign;
`test = iloc[12500:]` → 0 threat + 12,500 benign.

**Status: superseded.** The Section 5.4 analysis no longer uses this split. Both arms are
now computed by `scripts/rerun_5_4_v3.py` and `scripts/rerun_5_4_v3_rl.py`, which draw 20
independent outer splits — random benign calibration/evaluation halves for the real-data
arm, and 20 seed partitions sampled from the C(10,5)=252 possible five-seed groupings for
the RL arm — and report the mean conditional overshoot with a 95% confidence interval over
those splits (`results/table6_v3.csv`, `results/figure4_v7.png`). This is the analysis
reported in the manuscript.

The conclusion is unchanged and slightly stronger: under randomized splitting the conformal
mean absolute deviation from the continuous-score reference is 0.024 on the real-data arm
(0.037 under the earlier fixed split), and the deviation is negative in all 23 feasible
cells — the conformal threshold never exceeds the reference.

`A2_real_scores.py` is retained unmodified because it is the artifact that produced the
earlier outputs in `results/A2_real_scores/`, which are superseded but not deleted.

## 2. Reward Config Keys — Two Inert Fields Removed

**Files:** `reproducibility/hyperparameters.yaml`, `reproducibility/makaleA_config.yaml`

Two reward fields in the config were **read by `reward.py:104,106` but never used**
in `compute_step_reward()`. They have been removed from the release configs to
prevent a user from changing them and expecting a different agent.

| Config key | Config value | Actual training value | Where defined |
|------------|-------------|----------------------|---------------|
| `reward.false_positive` | −1.5 (inert) | **−2.5** | Hardcoded literal at `reward.py:180` |
| `reward.correct_close` | +0.5 (inert) | **+1.5** | `self.correct_close_bonus` hardcoded at `reward.py:117`, used at L183 |

**Alive config keys** (config value = training value, code reads and uses them):

| Key | Value | Used at |
|-----|-------|---------|
| `correct_detection` | +1.0 | `reward.py:103` → L178 |
| `missed_threat` | −2.0 | `reward.py:105` → L185 |
| `useful_enrichment` | +0.3 | `reward.py:107` → L201 |
| `mitre_bonus` | +0.3 | `reward.py:108` → L205 |
| `step_penalty` | −0.05 | `reward.py:109` → L163 |
| `curiosity_bonus_coeff` | +0.1 | `reward.py:110` → L210 |

The three v3 hardcoded values (`timeout_penalty = −2.5`, `decision_bonus = 0.3`,
`correct_close_bonus = 1.5`) are defined at `reward.py:113-117` and do not read
from any config file. `reward.py` is **not modified** — it is the artifact that
produced the reported numbers.

## 3. Seed-Partition Sensitivity of the RL Deferral Table (informational)

`results/table4_partitions.csv` reports the three-zone allocation and realized rates for all
252 five-seed calibration/evaluation partitions, on both evaluation datasets. It is released
as evidence, not as a manuscript result.

The deferral-band table in the manuscript is produced by `E11_deferral_band.py`, which pools
episodes across all ten policies and splits them by random index permutation rather than by
seed. The partition sweep shows why that matters: averaged over the 252 seed partitions both
budgets hold (α̂ = 0.0091, β̂ = 0.0082 at α = β = 0.01 on CIC-IDS2018), but individual
partitions vary widely, and the arbitrary `seeds[:5]` grouping happens to breach both
(α̂ = 0.0154, β̂ = 0.0246 — the 92nd and 97th percentiles). No manuscript number uses that
grouping.
