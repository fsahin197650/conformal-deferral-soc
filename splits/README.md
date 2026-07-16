# Calibration and Evaluation Splits

## RL (Table 5 & 6, Figure 4)
- Source: results/E0_score_dump/scores.parquet
- Calibration: SEEDS[:5] = [42, 123, 256, 789, 1024]
- Evaluation:  SEEDS[5:] = [2048, 3333, 4096, 5555, 7777]
- Split defined in: E3_calibration_sensitivity.py:147-149

## Real-data / LR (Table 5 & 6, Figure 4)
- Source: results/E8_classifiers/E8_scores.parquet
- Split: cal = sub.iloc[:n//2], test = sub.iloc[n//2:]
- Defined in: A2_real_scores.py:264-265
- NOTE: The input data is threat-first ordered (stratified_subsample outputs
  threats before benign). This means the calibration half contains all threats.
  See KNOWN_ISSUES.md for details. The overshoot metric is unaffected because
  it uses only benign scores.

## Pool definitions
- Variant A (BE subset): y_true==0 AND base_action=="escalate"
- Variant B (full benign): y_true==0
- Table 6 uses Variant B (full benign pool).
