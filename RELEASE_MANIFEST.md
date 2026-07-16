# RELEASE MANIFEST

## Promise-to-Artifact Map

Rows where `Satisfied?` = NO appear first. **Two rows require manuscript edits.**

| Paper location | Promise (verbatim) | File(s) in release/ | Satisfied? | Notes |
|---|---|---|---|---|
| §4.1 | "The simulator is released so the three oracle-leakage checks can be reproduced" | `simulator/threat_hunt_env.py`, `simulator/validation_checks.py`, `simulator/reward.py`, `simulator/curiosity.py`, `simulator/confidence_gate.py`, `simulator/hardened_env.py`, `simulator/fusion_env.py` | **YES** | Simulator source + standalone `validation_checks.py` implementing all three checks: (i) label-conditional monotonicity, (ii) stochastic non-determinism, (iii) separability upper bound. All pass on the released episode dump. The check logic was previously implicit in `E4_score_distribution.py` outputs; now packaged as a runnable script. |
| §4.2 | "The harmonization map, the excluded fields, the constant-feature list, and an attack-type correspondence table (including spelling variants such as Infilteration/Infiltration) are released with the code." | `harmonization/harmonization_map.csv` (74 rows), `harmonization/excluded_fields.txt`, `harmonization/dead_features.txt` (4 features), `harmonization/attack_type_map.csv` | **YES** | All four artifacts present. Excluded fields generated from code (E8:420). |
| §4.2 | "...the incompatibility report is included in the repository" (UNSW-NB15 vs CIC) | `harmonization/unsw_incompatibility.txt` | **YES** | 0 overlapping features after normalization. |
| §5.4 | "full sweep in Figure 4 and Appendix D" — no Appendix D exists | `results/table6_final.csv` (full α × n_b × method sweep with Beta reference) | **YES** | `table6_final.csv` contains every cell; paper should point to this file instead of the non-existent Appendix D. |
| §7 | LLM band-investigator pilot — prompts v1 and v2, and the raw model outputs | `llm_pilot/E12_llm_band.py` (v1 prompt at L84–L100), `llm_pilot/E12_v2_llm_band.py` (v2 prompt at L123–L149), `llm_pilot/v1_raw_decisions.csv`, `llm_pilot/v2_decisions.csv` | **YES** | Prompts are embedded in the scripts (not separate files). Raw outputs include `raw_output` column with verbatim LLM responses. |
| App. A.4 | "a configuration file in the released repository specifies a lower timestep budget than the runs actually used ... the file is corrected in the release" | `reproducibility/hyperparameters.yaml` (corrected: `total_timesteps: 1000000`) | **YES** | 7 fields corrected total (see RELEASE_FINDINGS.md R1). |
| App. A | Scripts that regenerate every table and figure | `scripts/` (35 Python scripts + 1 shell script) | **YES** | Every experiment (E0–E12, A2, Table/Figure generators) has a script. Requires public datasets + dependencies. |
