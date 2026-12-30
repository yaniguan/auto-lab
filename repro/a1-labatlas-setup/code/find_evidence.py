#!/usr/bin/env python3
"""Locate Harbor reward/evidence files across both flat and nested trial layouts."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def find_task_rewards(output_dir: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for reward_file in sorted(output_dir.rglob("reward.txt")):
        raw = reward_file.read_text(encoding="utf-8", errors="replace").strip()
        try:
            val = float(raw)
        except ValueError:
            continue
        task_id = None
        for part in reversed(reward_file.parts):
            for tok in part.replace("-", "_").split("_"):
                if tok.isdigit() and len(tok) == 3:
                    task_id = tok
                    break
            if task_id:
                break
        if task_id:
            results[task_id] = {"reward": val, "path": str(reward_file.relative_to(output_dir))}
    return results


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--output-dir", required=True, type=Path)
    ap.add_argument("--out-json", type=Path)
    args = ap.parse_args()
    found = find_task_rewards(args.output_dir)
    payload = {"tasks_scored": len(found), "tasks": found}
    if args.out_json:
        args.out_json.parent.mkdir(parents=True, exist_ok=True)
        args.out_json.write_text(json.dumps(payload, indent=2) + "\n", encoding="utf-8")
    else:
        print(json.dumps(payload, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
