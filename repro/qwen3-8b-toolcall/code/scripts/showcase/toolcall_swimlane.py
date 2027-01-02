"""Draw a swimlane timeline from Nsight Systems NVTX and CUDA kernel data."""
from __future__ import annotations

import argparse
import sqlite3
from pathlib import Path


def table_exists(con: sqlite3.Connection, name: str) -> bool:
    return con.execute("SELECT 1 FROM sqlite_master WHERE type IN ('table','view') AND name=?", (name,)).fetchone() is not None


def draw(rep: Path) -> Path:
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    db = rep.with_suffix(".sqlite")
    con = sqlite3.connect(str(db))
    lanes: dict[str, list[tuple[int, int]]] = {}
    if table_exists(con, "NVTX_EVENTS"):
        q = """SELECT n.start, n.end, COALESCE(n.text, s.value, 'NVTX')
               FROM NVTX_EVENTS n LEFT JOIN StringIds s ON n.textId = s.id
               WHERE n.end IS NOT NULL"""
        for start, end, name in con.execute(q):
            lanes.setdefault("NVTX " + str(name), []).append((start, end))
        lanes = dict(sorted(lanes.items(), key=lambda kv: -sum(e - s for s, e in kv[1]))[:10])
    if table_exists(con, "CUPTI_ACTIVITY_KIND_KERNEL"):
        for start, end, stream in con.execute("SELECT start, end, streamId FROM CUPTI_ACTIVITY_KIND_KERNEL"):
            lanes.setdefault(f"GPU kernels stream {stream}", []).append((start, end))
    if table_exists(con, "CUPTI_ACTIVITY_KIND_MEMCPY"):
        lanes["GPU memory copies"] = list(con.execute("SELECT start, end FROM CUPTI_ACTIVITY_KIND_MEMCPY"))
    con.close()
    lanes = {k: v for k, v in lanes.items() if v}
    if not lanes:
        raise RuntimeError(f"no timeline events in {db}")
    t0 = min(s for v in lanes.values() for s, _ in v)
    fig, ax = plt.subplots(figsize=(16, max(4, 0.55 * len(lanes) + 1.5)))
    names = list(lanes)
    palette = plt.get_cmap("tab10")
    for i, name in enumerate(names):
        events = sorted(lanes[name])
        # Merge nearby events for rendering only; the .nsys-rep retains every event.
        merged: list[list[int]] = []
        gap = max(1, (max(e for _, e in events) - t0) // 5000)
        for s, e in events:
            if merged and s <= merged[-1][1] + gap:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])
        color = "tab:green" if name.startswith("GPU") else palette(i % 10)
        ax.broken_barh([((s - t0) / 1e9, max((e - s) / 1e9, 1e-6)) for s, e in merged], (i - 0.35, 0.7),
                       facecolors=color)
    ax.set_yticks(range(len(names)))
    ax.set_yticklabels(names)
    ax.invert_yaxis()
    ax.set_xlabel("Time since first recorded event (s)")
    ax.set_title(f"Nsight Systems timeline: {rep.parent.name}")
    fig.tight_layout()
    out = rep.parent / "swimlane.png"
    fig.savefig(out, dpi=150)
    plt.close(fig)
    return out


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--profile", required=True)
    args = ap.parse_args()
    reps = sorted(Path(args.profile).glob("nsys_*/showcase.nsys-rep"))
    if not reps:
        raise SystemExit("no Nsight Systems reports found")
    for rep in reps:
        print(draw(rep))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
