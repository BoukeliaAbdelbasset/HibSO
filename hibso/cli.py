"""DASSO command-line interface."""
from __future__ import annotations

import argparse
import importlib
import json
import platform
import sys
from pathlib import Path

import yaml


def _cmd_doctor(_args):
    pkgs = ["numpy", "scipy", "pandas", "torch", "torch_geometric", "shapely", "geopandas", "triangle",
            "osqp", "anndata", "scanpy", "h5py", "pyarrow", "sklearn", "statsmodels", "matplotlib", "huggingface_hub"]
    print(f"Python {platform.python_version()} on {platform.platform()}")
    ok = True
    for p in pkgs:
        try:
            m = importlib.import_module(p)
            print(f"  [OK] {p}: {getattr(m, '__version__', 'installed')}")
        except Exception as ex:
            ok = False
            print(f"  [MISSING] {p}: {type(ex).__name__}")
    try:
        import torch
        print(f"  CUDA available: {torch.cuda.is_available()} (devices: {torch.cuda.device_count()})")
    except ImportError as ex:
        print(f"  [WARN] torch CUDA check unavailable: {ex}")
    try:
        from hibso.baselines import list_baselines
        print(f"  Registered baselines ({len(list_baselines())}): {', '.join(list_baselines())}")
    except Exception as ex:
        print(f"  [WARN] baselines load error: {ex}")
    return 0 if ok else 1


def _cmd_data(args):
    from hibso.data import acquisition

    root = Path(args.root).resolve()
    if args.data_cmd == "list":
        for row in acquisition.list_datasets():
            print(json.dumps(row))
    elif args.data_cmd == "sync":
        res = acquisition.sync(profile=args.profile, root=root)
        print(json.dumps(res, indent=2, default=str))
    elif args.data_cmd == "validate":
        res = acquisition.validate(root=root)
        print(json.dumps({"ok": res.get("ok"), "summary": str(res)[:400]}, indent=2))
    return 0


def _cmd_preprocess(args):
    from hibso.data.preprocessing import preprocess_gse300147

    cfg = {}
    if args.config and Path(args.config).exists():
        cfg = yaml.safe_load(Path(args.config).read_text()) or {}
    pp = cfg.get("preprocess", {})
    res = preprocess_gse300147(
        root=args.root,
        min_counts=int(pp.get("min_counts", 10)),
        target_tris=int(pp.get("target_tris", 900)),
        max_obs_per_slide=int(pp.get("max_obs_per_slide", 12000)),
        seed=int(cfg.get("seed", 0)),
    )
    print(json.dumps(res, indent=2))
    return 0


def _run_script(script_rel: str, extra: list[str] | None = None):
    import subprocess

    script = Path(__file__).resolve().parents[2] / script_rel
    if not script.exists():
        print(f"Script not found: {script}", file=sys.stderr)
        return 1
    cmd = [sys.executable, str(script)] + (extra or [])
    return subprocess.call(cmd)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="dasso", description="DASSO: Discontinuity-Aware Spline Learning Operator CLI")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_doc = sub.add_parser("doctor", help="Check environment, dependencies, hardware, and baselines")
    p_doc.set_defaults(func=_cmd_doctor)

    p_data = sub.add_parser("data", help="Manage datasets (list, sync, validate)")
    ds = p_data.add_subparsers(dest="data_cmd", required=True)
    pl = ds.add_parser("list", help="List configured datasets")
    pl.add_argument("--root", default=".")
    pl.set_defaults(func=_cmd_data)
    psy = ds.add_parser("sync", help="Download dataset profile (smoke|pilot|full)")
    psy.add_argument("--profile", default="pilot", choices=["smoke", "pilot", "full"])
    psy.add_argument("--root", default=".")
    psy.set_defaults(func=_cmd_data)
    pv = ds.add_parser("validate", help="Validate downloaded datasets")
    pv.add_argument("--root", default=".")
    pv.set_defaults(func=_cmd_data)

    p_pp = sub.add_parser("preprocess", help="Preprocess downloaded spatial transcriptomics cohorts")
    p_pp.add_argument("--config", default="configs/base.yaml")
    p_pp.add_argument("--root", default=".")
    p_pp.set_defaults(func=_cmd_preprocess)

    p_exp = sub.add_parser("experiment", help="Run named experiments")
    p_exp.add_argument("suite", choices=["synthetic", "smooth", "discontinuity", "real", "inductive", "scaling", "all"])
    p_exp.set_defaults(func=lambda a: _run_script("scripts/run_experiments.py", ["--suite", a.suite]))

    p_tr = sub.add_parser("train", help="Train cross-patient inductive DASSO operator")
    p_tr.add_argument("--config", default="configs/model.yaml")
    p_tr.set_defaults(func=lambda a: _run_script("scripts/run_experiments.py", ["--suite", "inductive"]))

    p_ev = sub.add_parser("evaluate", help="Run patient-level cross-validation evaluation")
    p_ev.add_argument("--config", default="configs/experiments.yaml")
    p_ev.set_defaults(func=lambda a: _run_script("scripts/run_experiments.py", ["--suite", "real"]))

    p_bm = sub.add_parser("benchmark", help="Run baseline comparison benchmarks")
    p_bm.set_defaults(func=lambda a: _run_script("scripts/run_experiments.py", ["--suite", "baselines"]))

    p_ab = sub.add_parser("ablate", help="Run ablation ladder A0-A12")
    p_ab.set_defaults(func=lambda a: _run_script("scripts/run_ablation_suite.py"))

    p_fg = sub.add_parser("figures", help="Reproduce all publication figures from saved results")
    p_fg.set_defaults(func=lambda a: _run_script("scripts/reproduce_figures.py"))

    p_rep = sub.add_parser("report", help="Generate reproducibility report")
    p_rep.set_defaults(func=lambda a: (print(str(__import__("hibso.evaluation.reporting", fromlist=["build_reproducibility_report"]).build_reproducibility_report("."))) or 0))

    args = ap.parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())

