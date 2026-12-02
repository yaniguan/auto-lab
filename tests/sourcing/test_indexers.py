"""Tests for reaction/SDF indexers, atomic checksum downloads, and AiZynthFinder config generation."""

from __future__ import annotations

import hashlib
import importlib.util
from pathlib import Path

import httpx
import pytest

from autolab.decision.sourcing.canonical import atomic_download

REPO_ROOT = Path(__file__).resolve().parents[2]


def _load_script_module(script_name: str):
    path = REPO_ROOT / "scripts" / script_name
    spec = importlib.util.spec_from_file_location(script_name[:-3], path)
    assert spec and spec.loader
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod








def test_atomic_download_verifies_sha256_replaces_corrupt_and_cleans_part(tmp_path: Path) -> None:
    payload = b"verified model weights payload" * 100
    good_sha = hashlib.sha256(payload).hexdigest()
    dest = tmp_path / "weights.bin"

    # Pre-seed a corrupted partial file (simulating an interrupted download)
    dest.write_bytes(b"truncated_corrupted_prefix")

    def good_handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=payload,
            headers={"Content-Length": str(len(payload))},
        )

    client = httpx.Client(transport=httpx.MockTransport(good_handler))

    # Wrong expected SHA-256 must raise ValueError, remove `.part`, and NOT overwrite with bad data
    with pytest.raises(ValueError, match="SHA-256 mismatch"):
        atomic_download(
            "https://example.org/weights.bin",
            dest,
            expected_sha256="0" * 64,
            client=client,
        )
    assert not dest.with_suffix(".bin.part").exists()

    # Correct SHA-256 detects existing `dest` is corrupt, re-downloads to `.part`, and atomically replaces!
    actual = atomic_download(
        "https://example.org/weights.bin",
        dest,
        expected_sha256=good_sha,
        expected_size=len(payload),
        client=client,
    )
    assert actual == good_sha
    assert dest.read_bytes() == payload
    assert not dest.with_suffix(".bin.part").exists()
