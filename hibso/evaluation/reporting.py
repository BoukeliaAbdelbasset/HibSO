"""Reproducibility & experiment reporting utilities."""
from __future__ import annotations

import json
import platform
import subprocess
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd


def env_snapshot() -> dict:
    try:
        git_rev = subprocess.check_output(["git", "rev-parse", "HEAD"], stderr=subprocess.DEVNULL).decode().strip()
    except Exception:
        git_rev = "unknown"
    return {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "git_rev": git_rev,
    }


def save_json(obj: dict, path: str | Path) -> Path:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(obj, indent=2, default=str))
    return p


def build_reproducibility_report(root: str | Path = ".") -> Path:
    root = Path(root)
    lines = ["# DASSO Reproducibility Report", "", f"Generated: {datetime.now(timezone.utc).isoformat(timespec='seconds')}", ""]
    lines.append("## Environment")
    snap = env_snapshot()
    for k, v in snap.items():
        lines.append(f"- **{k}**: `{v}`")
    lines.append("")
    lines.append("## Saved Result Artifacts")
    for sub in ("results/metrics", "results/tables", "results/figures"):
        d = root / sub
        if d.exists():
            files = sorted(p.relative_to(root) for p in d.rglob("*") if p.is_file())
            lines.append(f"### `{sub}` ({len(files)} files)")
            for f in files[:60]:
                lines.append(f"- `{f}`")
            lines.append("")
    manifest = root / "data/metadata/dataset_manifest.csv"
    if manifest.exists():
        df = pd.read_csv(manifest)
        lines.append(f"## Dataset Manifest (`{len(df)}` rows, `{df['patient_id'].nunique() if 'patient_id' in df.columns else 'n/a'}` unique patient_id entries)")
        lines.append("")
    out = root / "results/reproducibility_report.md"
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text("\n".join(lines))
    return out

