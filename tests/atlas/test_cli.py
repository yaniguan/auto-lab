"""CLI (`lab-atlas`) and repository English-only tests."""

from __future__ import annotations

import subprocess


from autolab.decision.atlas.catalog import REPO_ROOT






def test_zero_cjk_characters_across_repository() -> None:
    """Ensure 100% English prose/comments across all repository text files."""
    out = subprocess.check_output(
        ["git", "-C", str(REPO_ROOT), "ls-files", "-c", "-o", "--exclude-standard"],
        text=True,
        encoding="utf-8",
    )
    for rel in out.splitlines():
        path = REPO_ROOT / rel
        if not path.is_file():
            continue
        text = path.read_text(encoding="utf-8")
        for ch in text:
            code = ord(ch)
            assert not (
                0x4E00 <= code <= 0x9FFF
                or 0x3400 <= code <= 0x4DBF
                or 0x3000 <= code <= 0x303F
                or 0xFF00 <= code <= 0xFFEF
            ), f"Non-English CJK character {ch!r} found in {rel}"
