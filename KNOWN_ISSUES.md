# Known Issues

## 1. A2 Positional Split — Threat-First Ordering

**File:** `scripts/A2_real_scores.py:264-265`
**Code:** `cal = df.iloc[:n//2]`, `test = df.iloc[n//2:]`

**Bug:** The input data from `E8_cross_dataset.py:526` (via `stratified_subsample`)
concatenates threats before benign alerts. The positional split therefore assigns ALL
threats to the calibration half and ZERO threats to the test half.

For LR/CIC-IDS2017-holdout (25,000 rows, 4,916 threat, 20,084 benign):
- `cal = iloc[:12500]` → 4,916 threat + 7,584 benign
- `test = iloc[12500:]` → 0 threat + 12,500 benign

**Impact assessment (T4_REPORT.md):**
- The ONLY metric computed on this split path is **conditional overshoot** (pass-rate
  of benign scores exceeding the threshold). This metric uses ONLY benign scores.
- The zero-threat test half does **not** affect overshoot, because threats are not
  part of the denominator or numerator.
- **No published number is invalidated.**

**Why not fix it:** Changing the split to a stratified shuffle changes the benign
pool sizes (7,584 → 10,042 cal, 12,500 → 10,042 test), which moves the overshoot
values by up to 0.272. The published numbers are tied to the positional split.
Fixing the code would require re-running the entire table and updating the manuscript.

**Affected outputs:** `results/A2_real_scores/e3_sensitivity_table.csv` (Table 5 real-data rows)
**Unaffected outputs:** All other tables use either no split (Table 2, 4), random
permutation splits (Table 7, A2 E2-equiv), or seed-based splits (Table 5 RL rows).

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
