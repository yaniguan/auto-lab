#!/usr/bin/env python3
"""Prepare per-arm evaluation configs from exported Ouroboros checkpoints and aggregate 24-angle results."""
from __future__ import annotations

import argparse
import copy
import json
from pathlib import Path
import yaml


def cmd_prepare(args: argparse.Namespace) -> None:
    import torch

    base_cfg = yaml.safe_load(Path(args.base_config).read_text())
    st = torch.load(args.ckpt, map_location="cpu", weights_only=False)
    cfg = copy.deepcopy(base_cfg)
    if "config" in st:
        if "model" in st["config"]:
            cfg["model"] = copy.deepcopy(st["config"]["model"])
        if "data" in st["config"] and "image_size" in st["config"]["data"]:
            cfg.setdefault("data", {})["image_size"] = st["config"]["data"]["image_size"]

    run_dir = Path(args.run_dir)
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir = run_dir / "ckpt"
    ckpt_dir.mkdir(parents=True, exist_ok=True)

    # Save exact vocabulary from checkpoint
    vocab_path = run_dir / "vocab.json"
    if "vocab" in st:
        vocab_path.write_text(json.dumps(st["vocab"], indent=2) + "\n")
        cfg.setdefault("data", {})["vocab"] = str(vocab_path)

    # Rewrite all data/eval roots to the freshly built local shards directory (no /content paths)
    shards_dir = str(Path(args.data_shards).resolve())
    cfg.setdefault("data", {})["synthetic_root"] = shards_dir
    for _name, s in cfg.get("eval", {}).get("sets", {}).items():
        if isinstance(s, dict) and "root" in s:
            s["root"] = shards_dir
    cfg.setdefault("validation", {})["enabled"] = False
    if "root" in cfg.get("validation", {}):
        cfg["validation"]["root"] = shards_dir

    (run_dir / "config.yaml").write_text(yaml.safe_dump(cfg, sort_keys=False))
    last_pt = ckpt_dir / "last.pt"
    if last_pt.exists() or last_pt.is_symlink():
        last_pt.unlink()
    last_pt.symlink_to(Path(args.ckpt).resolve())


def aggregate_summaries(runs_root: Path) -> dict:
    arm_map = {
        "A": "A",
        "B": "B",
        "C-pure": "C",
        "Cplus-pure": "Cplus",
    }
    arms_out = {}
    for run_name, out_key in arm_map.items():
        sp = runs_root / run_name / "eval" / "summary.json"
        if not sp.is_file():
            raise FileNotFoundError(f"missing per-arm eval summary: {sp}")
        summary = json.loads(sp.read_text())
        sweep_entries = [
            e for e in summary.get("entries", [])
            if str(e.get("set", "")).endswith(":sweep")
        ]
        if not sweep_entries:
            raise ValueError(f"no :sweep entries in {sp}")
        exacts = [float(e["exact"]) for e in sweep_entries]
        upright = [float(e["exact"]) for e in sweep_entries if float(e.get("angle", -1.0)) == 0.0]
        if not upright:
            raise ValueError(f"no angle=0.0 :sweep entry in {sp}")
        arms_out[out_key] = {
            "sweep_24_angles": {
                "n_angles": len(exacts),
                "mean_24_angles_exact": {"mean": sum(exacts) / len(exacts)},
                "upright_0_exact": {"mean": upright[0]},
            }
        }
    return {"arms": arms_out}


def cmd_aggregate(args: argparse.Namespace) -> None:
    payload = aggregate_summaries(Path(args.runs_root))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(payload, indent=2) + "\n")


def main() -> int:
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    p1 = sub.add_parser("prepare")
    p1.add_argument("--ckpt", required=True)
    p1.add_argument("--base-config", required=True)
    p1.add_argument("--data-shards", required=True)
    p1.add_argument("--run-dir", required=True)
    p1.set_defaults(func=cmd_prepare)

    p2 = sub.add_parser("aggregate")
    p2.add_argument("--runs-root", required=True)
    p2.add_argument("--out", required=True)
    p2.set_defaults(func=cmd_aggregate)

    args = ap.parse_args()
    args.func(args)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
