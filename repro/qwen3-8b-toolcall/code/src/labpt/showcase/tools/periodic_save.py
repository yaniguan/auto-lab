"""Save the LoRA adapter every N optimizer steps during SFT or GRPO.

The showcase trainers save only at the end. ``PeriodicAdapterSaver`` wraps the
step logger: after every ``every`` logged steps it writes the adapter (not the
merged model) to ``<out>/checkpoints/step_XXXXXX``. Saving the adapter does not
modify the live model.
"""

from __future__ import annotations

import json
import time
from pathlib import Path
from typing import Any


class PeriodicAdapterSaver:
    def __init__(self, logger: Any, model: Any, tokenizer: Any, out_dir: str | Path, every: int = 25) -> None:
        self.logger = logger
        self.model = model
        self.tokenizer = tokenizer
        self.dir = Path(out_dir) / "checkpoints"
        self.every = int(every)
        self.saved: list[dict[str, Any]] = []

    def __getattr__(self, name: str) -> Any:
        return getattr(self.logger, name)

    def add(self, row: Any) -> None:
        self.logger.add(row)
        step = int(row.step) + 1  # completed steps
        if self.every > 0 and step % self.every == 0:
            self.save(step)

    def save(self, step: int) -> Path:
        dst = self.dir / f"step_{step:06d}"
        dst.mkdir(parents=True, exist_ok=True)
        t0 = time.time()
        self.model.save_pretrained(dst, safe_serialization=True)
        self.tokenizer.save_pretrained(dst)
        self.saved.append({"step": step, "path": str(dst), "save_s": round(time.time() - t0, 2)})
        (self.dir / "index.json").write_text(json.dumps(self.saved, indent=1))
        (dst / "COMPLETE").write_text("complete" + chr(10))
        print(f"saved checkpoint at step {step} -> {dst}", flush=True)
        return dst
