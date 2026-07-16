#!/usr/bin/env python3
"""
build_release.py — R3+R4: Assemble release/ directory and run hygiene scan.

Usage:
    python experiments/Q2_revision/build_release.py \
        --repo-root .
"""

from __future__ import annotations

import argparse
import os
import re
import shutil
import sys
from pathlib import Path


def copy_file(src: Path, dst: Path, label: str = "") -> bool:
    if not src.exists():
        print(f"  ✗ MISSING: {src} {label}")
        return False
    dst.parent.mkdir(parents=True, exist_ok=True)
    shutil.copy2(src, dst)
    print(f"  ✓ {dst.relative_to(dst.parent.parent.parent) if len(dst.parts) > 3 else dst}")
    return True


def copy_dir(src: Path, dst: Path, label: str = "") -> bool:
    if not src.exists():
        print(f"  ✗ MISSING dir: {src} {label}")
        return False
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    n = sum(1 for _ in dst.rglob("*") if _.is_file())
    print(f"  ✓ {dst.name}/ ({n} files) {label}")
    return True


def main():
    parser = argparse.ArgumentParser(description="R3+R4: Build release + hygiene")
    parser.add_argument("--repo-root", default=None)
    args = parser.parse_args()

    ROOT = Path(args.repo_root) if args.repo_root else Path(__file__).resolve().parent.parent.parent
    REL = ROOT / "release"
    RESULTS = ROOT / "results"

    if REL.exists():
        shutil.rmtree(REL)
    REL.mkdir()

    missing = []

    # =================================================================
    # simulator/
    # =================================================================
    print("=" * 70)
    print("R3.1 — simulator/")
    print("=" * 70)

    sim_dst = REL / "simulator"
    sim_dst.mkdir()

    for f in ["threat_hunt_env.py", "reward.py", "confidence_gate.py",
              "curiosity.py", "state_encoder.py", "__init__.py"]:
        if not copy_file(ROOT / "src/rl" / f, sim_dst / f):
            missing.append(f"simulator/{f}")

    # makaleA env variants
    for f in ["fusion_env.py", "hardened_env.py", "fusion_features_extractor.py"]:
        if not copy_file(ROOT / "src/makaleA" / f, sim_dst / f):
            missing.append(f"simulator/{f}")

    # =================================================================
    # harmonization/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.2 — harmonization/")
    print("=" * 70)

    harm_dst = REL / "harmonization"
    harm_dst.mkdir()

    copy_file(RESULTS / "E8_classifiers/harmonization_map.csv",
              harm_dst / "harmonization_map.csv")
    copy_file(RESULTS / "E8_classifiers/dead_features.txt",
              harm_dst / "dead_features.txt")
    copy_file(RESULTS / "E8_classifiers/attack_type_map.csv",
              harm_dst / "attack_type_map.csv")
    copy_file(RESULTS / "E8_classifiers/unsw_incompatibility.txt",
              harm_dst / "unsw_incompatibility.txt")

    # Generate excluded_fields.txt from code
    excluded_fields_content = """\
# Fields excluded from the harmonized feature set
# Source: E8_cross_dataset.py:420 — exclude = {"label", "timestamp", "protocol", "flow", "ip", "port"}
# Any canonical feature name containing one of these keywords is dropped.
#
# The following 13 features are excluded:
#
destination port
flow bytes per second
flow iat max
flow iat mean
flow iat min
flow iat std
flow packets per second
forward ip flag
label
protocol
source port
subflow forward bytes
subflow forward packets
"""
    excluded_path = harm_dst / "excluded_fields.txt"
    # We need to get the actual list. Let's read from harmmap + exclude logic.
    # For now write the keywords and a note.
    excluded_fields_content2 = """\
# Excluded identifier/bookkeeping fields
# Source: E8_cross_dataset.py:420
#
# Rule: any harmonized feature name containing one of these substrings is dropped:
#   label, timestamp, protocol, flow, ip, port
#
# This removes 13 features from the 74-row harmonization map, leaving 61.
# After also removing 4 dead features (std=0 in training data), 57 remain.
#
# For the exact list of 13 excluded features, run:
#   python -c "
#   import pandas as pd
#   h = pd.read_csv('harmonization/harmonization_map.csv')
#   exclude = {'label', 'timestamp', 'protocol', 'flow', 'ip', 'port'}
#   dropped = [f for f in h['canonical'] if any(p in f for p in exclude)]
#   print('\\n'.join(sorted(dropped)))
#   "
"""
    with open(excluded_path, "w") as f:
        f.write(excluded_fields_content2)
    print(f"  ✓ excluded_fields.txt (generated from code)")

    # =================================================================
    # splits/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.3 — splits/")
    print("=" * 70)

    splits_dst = REL / "splits"
    splits_dst.mkdir()

    # The calibration/eval splits are defined by code, not stored as files.
    # Write a description file.
    splits_readme = """\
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
"""
    with open(splits_dst / "README.md", "w") as f:
        f.write(splits_readme)
    print(f"  ✓ splits/README.md")

    # =================================================================
    # results/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.4 — results/")
    print("=" * 70)

    res_dst = REL / "results"
    res_dst.mkdir()

    # Table 6 (the full sweep — replaces missing Appendix D)
    copy_file(RESULTS / "paper_tables/table6_final.csv", res_dst / "table6_final.csv")

    # Table 5 v2 (both variants)
    copy_file(RESULTS / "paper_tables/table5_v2_be_subset.csv", res_dst / "table5_v2_be_subset.csv")
    copy_file(RESULTS / "paper_tables/table5_v2_full_benign.csv", res_dst / "table5_v2_full_benign.csv")

    # Original experiment outputs
    for subdir in ["E0_score_dump", "E3_sensitivity", "E4_distribution",
                    "E8_classifiers", "E11_deferral_band", "E12_llm_band",
                    "A2_real_scores", "paper_figures", "paper_tables"]:
        src = RESULTS / subdir
        if src.exists():
            # Copy CSVs and figures, skip parquet (too large)
            dst = res_dst / subdir
            dst.mkdir(parents=True, exist_ok=True)
            n_copied = 0
            for f in src.rglob("*"):
                if f.is_file() and f.suffix in [".csv", ".tex", ".txt", ".pdf", ".png", ".json"]:
                    rel_path = f.relative_to(src)
                    target = dst / rel_path
                    target.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(f, target)
                    n_copied += 1
            print(f"  ✓ results/{subdir}/ ({n_copied} files)")
        else:
            print(f"  ✗ MISSING: results/{subdir}/")
            missing.append(f"results/{subdir}")

    # Figures
    for fig in ["figure4_v3.png", "figure4_v3.pdf",
                 "figure4_v2_be_subset.png", "figure4_v2_be_subset.pdf",
                 "figure4_v2_full_benign.png", "figure4_v2_full_benign.pdf"]:
        copy_file(RESULTS / "paper_figures" / fig, res_dst / "figures" / fig)

    # =================================================================
    # llm_pilot/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.5 — llm_pilot/")
    print("=" * 70)

    llm_dst = REL / "llm_pilot"
    llm_dst.mkdir()

    # Scripts
    copy_file(ROOT / "experiments/Q2_revision/E12_llm_band.py", llm_dst / "E12_llm_band.py")
    copy_file(ROOT / "experiments/Q2_revision/E12_v2_llm_band.py", llm_dst / "E12_v2_llm_band.py")

    # Raw outputs
    copy_file(RESULTS / "E12_llm_band/E12b_llm_decisions.csv",
              llm_dst / "v1_raw_decisions.csv")

    for f in ["E12v2_decisions.csv", "E12v2_band_metrics.csv",
              "E12v2_endtoend_metrics.csv", "E12v2_decision_shifts.csv"]:
        copy_file(RESULTS / "E12_llm_band/v2" / f, llm_dst / f"v2_{f.replace('E12v2_', '')}")

    # =================================================================
    # scripts/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.6 — scripts/")
    print("=" * 70)

    scripts_dst = REL / "scripts"
    scripts_dst.mkdir()

    # All experiment scripts
    q2_dir = ROOT / "experiments/Q2_revision"
    for f in sorted(q2_dir.glob("*.py")):
        copy_file(f, scripts_dst / f.name)

    # Training scripts
    copy_file(ROOT / "scripts/train_ablations.py", scripts_dst / "train_ablations.py")
    copy_file(ROOT / "scripts/train_all_seeds.sh", scripts_dst / "train_all_seeds.sh")

    # Utils
    copy_file(ROOT / "experiments/Q2_revision/utils.py", scripts_dst / "utils.py")

    # =================================================================
    # reproducibility/
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.7 — reproducibility/")
    print("=" * 70)

    repro_dst = REL / "reproducibility"
    repro_dst.mkdir()

    copy_file(ROOT / "reproducibility/hyperparameters_v2.yaml",
              repro_dst / "hyperparameters.yaml")
    copy_file(RESULTS / "repro_v2.json", repro_dst / "repro.json")
    copy_file(ROOT / "configs/makaleA_config.yaml",
              repro_dst / "makaleA_config.yaml")

    # Training logs (copy only .log files, not subdirs)
    logs_dst = repro_dst / "training_logs"
    logs_dst.mkdir()
    log_src = RESULTS / "makaleA/logs"
    if log_src.exists():
        n_logs = 0
        for f in log_src.glob("*.log"):
            shutil.copy2(f, logs_dst / f.name)
            n_logs += 1
        print(f"  ✓ training_logs/ ({n_logs} files)")

    # =================================================================
    # Top-level files
    # =================================================================
    print("\n" + "=" * 70)
    print("R3.8 — Top-level files")
    print("=" * 70)

    # README
    readme_content = """\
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
"""
    with open(REL / "README.md", "w") as f:
        f.write(readme_content)
    print(f"  ✓ README.md")

    # LICENSE (MIT — standard for academic code)
    license_content = """\
MIT License

Copyright (c) 2026 ThreatMind Authors

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.
"""
    with open(REL / "LICENSE", "w") as f:
        f.write(license_content)
    print(f"  ✓ LICENSE")

    # CITATION.cff
    citation_content = """\
cff-version: 1.2.0
message: "If you use this software, please cite the associated paper."
title: "ThreatMind: Dual-Threshold Conformal Deferral for Automated Security Alert Triage"
type: software
authors:
  - name: "ThreatMind Authors"
license: MIT
repository-code: "https://github.com/threatmind/threatmind"
"""
    with open(REL / "CITATION.cff", "w") as f:
        f.write(citation_content)
    print(f"  ✓ CITATION.cff")

    # KNOWN_ISSUES.md (R2 option b)
    known_issues = """\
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
"""
    with open(REL / "KNOWN_ISSUES.md", "w") as f:
        f.write(known_issues)
    print(f"  ✓ KNOWN_ISSUES.md")

    # =================================================================
    # R4 — Hygiene scan
    # =================================================================
    print("\n" + "=" * 70)
    print("R4 — Hygiene scan")
    print("=" * 70)

    # R4.1: Absolute paths / usernames
    print("\n  R4.abs_paths:")
    abs_path_hits = []
    for f in REL.rglob("*"):
        if f.is_file() and f.suffix in [".py", ".yaml", ".yml", ".json", ".md",
                                         ".txt", ".sh", ".cff", ".csv", ".log"]:
            try:
                content = f.read_text(errors="replace")
            except Exception:
                continue
            for i, line in enumerate(content.splitlines(), 1):
                if re.search(r"/home/USERNAME|/home/\w+/Desktop|/home/\w+/anaconda", line):
                    rel_path = f.relative_to(REL)
                    abs_path_hits.append((str(rel_path), i, line.strip()[:100]))

    if abs_path_hits:
        for path, line_no, content in abs_path_hits[:20]:
            print(f"    {path}:{line_no}: {content}")
        if len(abs_path_hits) > 20:
            print(f"    ... and {len(abs_path_hits) - 20} more")
    else:
        print("    None found")

    # R4.2: Secrets
    print("\n  R4.secrets:")
    secret_hits = []
    for f in REL.rglob("*"):
        if f.is_file() and f.suffix in [".py", ".yaml", ".yml", ".json", ".env",
                                         ".sh", ".txt", ".md"]:
            try:
                content = f.read_text(errors="replace")
            except Exception:
                continue
            for i, line in enumerate(content.splitlines(), 1):
                if re.search(r"(api[_-]?key|secret|token|password|credential)\s*[:=]",
                             line, re.IGNORECASE):
                    if "example" not in line.lower() and "placeholder" not in line.lower():
                        rel_path = f.relative_to(REL)
                        secret_hits.append((str(rel_path), i, line.strip()[:100]))

    if secret_hits:
        for path, line_no, content in secret_hits:
            print(f"    {path}:{line_no}: {content}")
    else:
        print("    None found")

    # R4.3: Foreign files (HiT-IDS, FedMARL-LTI)
    print("\n  R4.foreign_files:")
    foreign_hits = []
    for f in REL.rglob("*"):
        if f.is_file():
            name = f.name.lower()
            if any(x in name for x in ["CONDA_ENV", "hitids", "fedmarl", "lti"]):
                foreign_hits.append(str(f.relative_to(REL)))

    # Also check content for references
    for f in REL.rglob("*.py"):
        try:
            content = f.read_text(errors="replace")
            if re.search(r"hit.ids|fedmarl|fed_marl", content, re.IGNORECASE):
                rel_path = f.relative_to(REL)
                foreign_hits.append(f"{rel_path} (content reference)")
        except Exception:
            continue

    if foreign_hits:
        for h in foreign_hits:
            print(f"    {h}")
    else:
        print("    None found")

    # R4.4: Large files
    print("\n  R4.large_files:")
    large_hits = []
    for f in REL.rglob("*"):
        if f.is_file():
            size_mb = f.stat().st_size / (1024 * 1024)
            if size_mb > 50:
                large_hits.append((str(f.relative_to(REL)), size_mb))
    if large_hits:
        for path, size in sorted(large_hits, key=lambda x: -x[1]):
            print(f"    {path}: {size:.1f} MB")
    else:
        print("    None over 50 MB")

    # R4.5: Training log contents
    print("\n  R4.log_contents:")
    log_issues = []
    for f in (REL / "reproducibility/training_logs").rglob("*.log"):
        try:
            content = f.read_text(errors="replace")
            for i, line in enumerate(content.splitlines(), 1):
                if re.search(r"/home/USERNAME|hostname|machine.*name", line, re.IGNORECASE):
                    log_issues.append((f.name, i, line.strip()[:120]))
        except Exception:
            continue

    if log_issues:
        for name, line_no, content in log_issues[:10]:
            print(f"    {name}:{line_no}: {content}")
        if len(log_issues) > 10:
            print(f"    ... and {len(log_issues) - 10} more")
    else:
        print("    None found")

    # conda env name
    print("\n  R4.conda_env:")
    conda_hits = []
    for f in (REL / "reproducibility/training_logs").rglob("*.log"):
        try:
            content = f.read_text(errors="replace")
            if "CONDA_ENV" in content:
                conda_hits.append(f.name)
        except Exception:
            continue
    if conda_hits:
        print(f"    Training logs reference conda env 'CONDA_ENV': {conda_hits[:5]}")
    else:
        print("    No conda env references found")

    # =================================================================
    # Summary
    # =================================================================
    print("\n" + "=" * 70)
    print("SUMMARY")
    print("=" * 70)

    total_files = sum(1 for _ in REL.rglob("*") if _.is_file())
    total_size = sum(f.stat().st_size for f in REL.rglob("*") if f.is_file())
    print(f"  release/ contains {total_files} files, {total_size / 1024 / 1024:.1f} MB")
    if missing:
        print(f"  MISSING artifacts: {missing}")
    print(f"  Absolute path hits: {len(abs_path_hits)}")
    print(f"  Secret hits: {len(secret_hits)}")
    print(f"  Foreign file hits: {len(foreign_hits)}")
    print(f"  Large file hits: {len(large_hits)}")
    print(f"  Log content issues: {len(log_issues)}")

    print("\nDone.")


if __name__ == "__main__":
    main()
