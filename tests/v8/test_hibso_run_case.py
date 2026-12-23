"""End-to-end test for HiBSO V8 per-sample & batch case runner (scripts/hibso_run_case.py)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

CODE_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(CODE_ROOT / "scripts"))

from hibso_run_case import run_single_case  # noqa: E402


def test_hibso_run_case_synthetic_csv(tmp_path: Path) -> None:
    rng = np.random.default_rng(123)
    n = 160
    xs = rng.uniform(0.0, 10.0, size=n)
    ys = rng.uniform(0.0, 10.0, size=n)
    step = (xs > 5.0).astype(float)
    expr = np.column_stack([
        step * 2.5 + rng.normal(0.0, 0.4, size=n),
        -step * 1.5 + rng.normal(0.0, 0.4, size=n),
        rng.normal(0.0, 0.5, size=n),
        rng.normal(0.0, 0.5, size=n),
    ])
    ids = [f"S{i:03d}" for i in range(n)]
    coords_p = tmp_path / "coords.csv"
    expr_p = tmp_path / "expr.csv"
    ann_p = tmp_path / "ann.csv"
    pd.DataFrame({"barcode": ids, "x": xs, "y": ys}).to_csv(coords_p, index=False)
    pd.DataFrame(expr, columns=[f"G{j}" for j in range(4)]).assign(barcode=ids).to_csv(expr_p, index=False)
    pd.DataFrame({"barcode": ids, "label": np.where(xs > 5.0, "Tumor", "Stroma")}).to_csv(ann_p, index=False)

    out_dir = tmp_path / "reports"
    res = run_single_case(
        sample_id="SYN_CASE",
        out_dir=out_dir,
        coords=coords_p,
        expr=expr_p,
        annotations=ann_p,
        B=29,
        seed=7,
        target_triangles=180,
    )

    sdir = out_dir / "SYN_CASE"
    assert (sdir / "report_SYN_CASE.html").exists()
    assert (sdir / "report_SYN_CASE.md").exists()
    assert (sdir / "metrics_SYN_CASE.json").exists()
    assert (sdir / "edges_SYN_CASE.csv").exists()

    html_txt = (sdir / "report_SYN_CASE.html").read_text(encoding="utf-8")
    assert "data:image/png;base64," in html_txt
    assert res["trust_badge"] in {"PASS", "CAUTION", "ABSTAIN"}

    loaded = json.loads((sdir / "metrics_SYN_CASE.json").read_text(encoding="utf-8"))
    assert loaded["sample_id"] == "SYN_CASE"
    assert loaded["n_interior_edges"] > 0
    assert loaded["boundary_agreement"] is not None

