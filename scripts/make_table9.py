#!/usr/bin/env python3
"""
make_table9.py — Generate Table 9 (Operational Workload, Hardened RL, per 1000 alerts).

No experiment re-running. Pure arithmetic from:
    results/E0_score_dump/scores.parquet   (threat ratio)
    results/E11_deferral_band/deferral_band_table.csv  (zone allocations, α̂, β̂)
    results/E11_deferral_band/band_composition.csv     (band threat ratio)

Outputs → results/paper_tables/
    Table9_operational_workload.csv
    Table9_operational_workload.txt
    Table9_provenance.txt

Run:
    python experiments/Q2_revision/make_table9.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent))
from utils import ensure_dir, get_project_root, set_seed

ROOT = get_project_root()

CONFIGS = [
    (0.01, 0.01),
    (0.01, 0.05),
    (0.05, 0.01),
    (0.05, 0.05),
]
PER = 1000  # per 1000 alerts


def main() -> None:
    set_seed(42)
    out_dir = ensure_dir(ROOT / "results" / "paper_tables")

    # --- Sources ---
    e0_path = ROOT / "results/E0_score_dump/scores.parquet"
    e11_path = ROOT / "results/E11_deferral_band/deferral_band_table.csv"
    comp_path = ROOT / "results/E11_deferral_band/band_composition.csv"

    for p in [e0_path, e11_path, comp_path]:
        if not p.exists():
            print(f"✗ MISSING: {p}")
            sys.exit(1)

    # --- Threat ratio from E0 (hardened, both datasets combined) ---
    scores = pd.read_parquet(e0_path)
    h = scores[scores["regime"] == "hardened"]
    n_total = len(h)
    n_threat = int((h["y_true"] == 1).sum())
    n_benign = int((h["y_true"] == 0).sum())
    threat_frac = n_threat / n_total
    benign_frac = n_benign / n_total
    threats_per_k = threat_frac * PER
    benign_per_k = benign_frac * PER
    print(f"[Table9] Hardened pool: {n_total} eps, threat={n_threat} ({threat_frac*100:.1f}%), "
          f"benign={n_benign} ({benign_frac*100:.1f}%)")
    print(f"  Per {PER}: threats={threats_per_k:.1f}, benign={benign_per_k:.1f}")

    # --- E11 data ---
    e11 = pd.read_csv(e11_path)
    rl_h = e11[(e11["source"] == "RL") & (e11["subset"] == "hardened")]
    comp = pd.read_csv(comp_path)
    rl_hc = comp[(comp["source"] == "RL") & (comp["subset"] == "hardened")]

    rows = []
    for alpha, beta in CONFIGS:
        r = rl_h[(rl_h["alpha"] == alpha) & (rl_h["beta"] == beta)]
        c = rl_hc[(rl_hc["alpha"] == alpha) & (rl_hc["beta"] == beta)]
        if len(r) == 0:
            print(f"  ✗ Missing E11 row: α={alpha}, β={beta}")
            continue
        r = r.iloc[0]
        c = c.iloc[0] if len(c) > 0 else None

        # Zone allocations per 1000
        auto_cls = round(r["pct_auto_cls"] * PER)
        auto_esc = round(r["pct_auto_esc"] * PER)
        deferred = round(r["pct_band"] * PER)

        # Band composition
        band_threat_ratio = c["band_threat_ratio_mean"] if c is not None else np.nan
        if not np.isnan(band_threat_ratio) and deferred > 0:
            def_threats = round(band_threat_ratio * deferred)
            def_benign = deferred - def_threats
        else:
            def_threats = 0
            def_benign = deferred

        # Expected errors from realized rates
        threats_auto_closed = round(r["realized_beta_mean"] * threats_per_k)
        benign_auto_escalated = round(r["realized_alpha_mean"] * benign_per_k)

        rows.append({
            "(α, β)": f"({alpha}, {beta})",
            "Auto-closed": auto_cls,
            "Auto-escalated": auto_esc,
            "Deferred": deferred,
            "— threats": def_threats,
            "— benign": def_benign,
            "Threats auto-closed": threats_auto_closed,
            "Benign auto-escalated": benign_auto_escalated,
        })

    df = pd.DataFrame(rows)

    # =====================================================================
    # Validation: (0.01, 0.01) → ≈ 434/303/263, threat_in_band ≈ 49%
    # =====================================================================
    v = df[df["(α, β)"] == "(0.01, 0.01)"]
    if len(v) > 0:
        v = v.iloc[0]
        ok_cls = abs(v["Auto-closed"] - 434) <= 2
        ok_esc = abs(v["Auto-escalated"] - 303) <= 2
        ok_def = abs(v["Deferred"] - 263) <= 2
        def_threat_pct = v["— threats"] / max(v["Deferred"], 1) * 100

        print(f"\n[VALIDATION] (0.01, 0.01):")
        print(f"  Auto-closed:     {v['Auto-closed']} (expect ≈434) → "
              f"{'✓' if ok_cls else '✗'}")
        print(f"  Auto-escalated:  {v['Auto-escalated']} (expect ≈303) → "
              f"{'✓' if ok_esc else '✗'}")
        print(f"  Deferred:        {v['Deferred']} (expect ≈263) → "
              f"{'✓' if ok_def else '✗'}")
        print(f"  Threat in band:  {def_threat_pct:.0f}% (expect ≈49%) → "
              f"{'✓' if abs(def_threat_pct - 49) < 3 else '✗'}")

        if not all([ok_cls, ok_esc, ok_def]):
            print(f"\n  ✗ VALIDATION FAILED")
            print(f"    Source: {e11_path}")
            sys.exit(1)

    # =====================================================================
    # Output
    # =====================================================================

    # CSV
    csv_path = out_dir / "Table9_operational_workload.csv"
    df.to_csv(csv_path, index=False)
    print(f"\n  ✓ {csv_path.name}")

    # Plain text
    txt_path = out_dir / "Table9_operational_workload.txt"
    cols = list(df.columns)
    widths = {c: max(len(c), df[c].astype(str).str.len().max()) for c in cols}
    header = " | ".join(c.ljust(widths[c]) for c in cols)
    sep = "-+-".join("-" * widths[c] for c in cols)
    lines = [
        f"Per {PER} alerts — Hardened regime, both datasets combined",
        f"Threat base rate: {threat_frac*100:.1f}% ({threats_per_k:.0f}/{PER})",
        "",
        header, sep,
    ]
    for _, row in df.iterrows():
        lines.append(" | ".join(str(row[c]).ljust(widths[c]) for c in cols))
    txt_content = "\n".join(lines)
    txt_path.write_text(txt_content)
    print(f"  ✓ {txt_path.name}")

    # Provenance
    prov_path = out_dir / "Table9_provenance.txt"
    prov_lines = [
        "Table 9 — Provenance Audit",
        "=" * 60,
        "",
        f"Threat ratio source: {e0_path}",
        f"  Hardened regime, both datasets combined.",
        f"  {n_total} episodes: {n_threat} threat, {n_benign} benign.",
        "",
        f"Zone allocation source: {e11_path}",
        f"  source='RL', subset='hardened', 10-permutation means.",
        "",
        f"Band composition source: {comp_path}",
        f"  band_threat_ratio_mean used for deferred threat/benign split.",
        "",
        "Arithmetic:",
        f"  Auto-closed = round(pct_auto_cls × {PER})",
        f"  Auto-escalated = round(pct_auto_esc × {PER})",
        f"  Deferred = round(pct_band × {PER})",
        f"  Threats auto-closed = round(β̂ × threats_per_{PER})",
        f"  Benign auto-escalated = round(α̂ × benign_per_{PER})",
    ]
    prov_path.write_text("\n".join(prov_lines))
    print(f"  ✓ {prov_path.name}")

    # Console
    print(f"\n{'='*100}")
    print(txt_content)
    print(f"{'='*100}")


if __name__ == "__main__":
    main()
