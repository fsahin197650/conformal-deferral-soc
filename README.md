# ThreatMind — Release Package

This directory contains the artifacts, scripts, and reproducibility materials
for the paper *"Dual-Threshold Conformal Deferral for Automated Security Alert Triage"*.

## Structure

| Directory | Contents |
|-----------|----------|
| `simulator/` | RL environment source (ThreatHuntEnv, reward, curiosity, confidence gate) |
| `harmonization/` | Feature harmonization map (74 features), excluded fields, dead features, attack-type correspondence, UNSW-NB15 incompatibility report |
| `splits/` | Documentation of calibration/evaluation split procedures |
| `results/` | All CSV/TeX outputs behind every table and figure, including `table6_final.csv` (full α × n_b sweep) |
| `llm_pilot/` | LLM band-investigator prompts (v1 and v2), raw model outputs, evaluation scripts |
| `scripts/` | One runnable script per experiment (E0–E12, A2, Figure/Table generation) |
| `reproducibility/` | Corrected `hyperparameters.yaml`, `repro.json`, `makaleA_config.yaml`, training logs |

## Not Included

- **Raw CIC-IDS2017/2018 datasets**: Available from the Canadian Institute for Cybersecurity (https://www.unb.ca/cic/datasets/)
- **Raw UNSW-NB15 dataset**: Available from UNSW Sydney (https://research.unsw.edu.au/projects/unsw-nb15-dataset)
- **Full scored corpora** (E8_scores.parquet, scores.parquet): ~100 MB combined; regenerable from released scripts + public datasets
- **Embedding cache** (cache/embeddings/): ~1 GB; regenerable

## Reproducing Results

```bash
# 1. Install dependencies
pip install -r requirements.txt

# 2. Download datasets to data/ (see links above)

# 3. Run experiment scripts in order:
python scripts/E8_cross_dataset.py          # Table 2, trains classifiers
python scripts/A2_real_scores.py            # Table 4-5 (real-data rows)
python scripts/E3_calibration_sensitivity.py # Table 5 (RL rows)
python scripts/E11_deferral_band.py         # Table 7
python scripts/t6_beta_reference.py         # Table 6 (Beta reference)
python scripts/figure4_v3.py               # Figure 4
```

## Known Issues

See `KNOWN_ISSUES.md` for documented caveats, including the A2 positional-split
ordering and its impact assessment.
