#!/usr/bin/env python3
"""Locate LabAtlas/Harbor scoring_evidence.json or reward.txt across nested trial layouts."""
from __future__ import annotations
import argparse, json
from pathlib import Path


def _extract_task_id(path: Path) -> str | None:
    for part in reversed(path.parts):
        for tok in part.replace("-", "_").split("_"):
            if tok.isdigit() and len(tok) == 3:
                return tok
    return None


def find_task_rewards(output_dir: Path) -> dict[str, dict]:
    results: dict[str, dict] = {}
    for ev_file in sorted(output_dir.rglob("scoring_evidence.json")):
        try:
            d = json.loads(ev_file.read_text(encoding="utf-8", errors="replace"))
            val = float(d.get("reward", d.get("score", 0.0)))
        except Exception:
            continue
        tid = _extract_task_id(ev_file)
        if tid:
            results[tid] = {"reward": val, "path": str(ev_file.relative_to(output_dir))}
    for reward_file in sorted(output_dir.rglob("reward.txt")):
        tid = _extract_task_id(reward_file)
        if not tid or tid in results:
            continue
        try:
            val = float(reward_file.read_text(encoding="utf-8", errors="replace").strip())
        except ValueError:
            continue
        results[tid] = {"reward": val, "path": str(reward_file.relative_to(output_dir))}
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
