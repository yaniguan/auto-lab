"""Regression checks for tool-calling checkpoint tokenizer loading."""
from __future__ import annotations

import json
import os
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[2]
_BACKUP_ENV = os.environ.get("TOOLCALL_BACKUP", "").strip()
BACKUP = Path(_BACKUP_ENV) if _BACKUP_ENV else None


def test_profile_does_not_export_adapter_only():
    text = (ROOT / "scripts/showcase/run_toolcall.sh").read_text()
    assert "export LABPT_ADAPTER_ONLY=1" not in text
    assert text.count("LABPT_ADAPTER_ONLY=1") == 4


def test_profile_log_does_not_tee_full_nvtx_summary():
    text = (ROOT / "scripts/showcase/profile_nsys.sh").read_text()
    assert '| tee "$OUT/nvtx_summary.txt"' not in text
    assert '> "$OUT/nvtx_summary.txt"' in text


def test_empty_checkpoint_directory_fails_tokenizer_load(tmp_path):
    transformers = pytest.importorskip("transformers")
    empty = tmp_path / "hf"
    empty.mkdir()
    with pytest.raises(ValueError, match="backend tokenizer"):
        transformers.AutoTokenizer.from_pretrained(empty)


@pytest.mark.skipif(BACKUP is None or not BACKUP.exists(), reason="set TOOLCALL_BACKUP to a restored adapter directory")
def test_saved_sft_and_grpo_tokenizers_load():
    transformers = pytest.importorskip("transformers")
    from safetensors import safe_open

    assert BACKUP is not None
    sft = BACKUP / "runs/showcase/toolcall/sft/adapter"
    grpo = BACKUP / "runs/showcase/toolcall/grpo_s0/adapter"
    paths = [p for p in (sft, grpo) if p.exists()]
    if not paths:
        pytest.skip("no restored adapter directories found under TOOLCALL_BACKUP")
    loaded = []
    for path in paths:
        tok = transformers.AutoTokenizer.from_pretrained(path)
        ids = tok.encode("<tool_call>", add_special_tokens=False)
        assert ids
        loaded.append(ids)
        with safe_open(path / "adapter_model.safetensors", framework="pt", device="cpu") as f:
            keys = list(f.keys())
        assert keys
        assert any("lora" in k.lower() for k in keys)
        cfg = json.loads((path / "tokenizer_config.json").read_text())
        assert cfg["tokenizer_class"] == "Qwen2Tokenizer"
    if len(loaded) == 2:
        assert loaded[0] == loaded[1]
