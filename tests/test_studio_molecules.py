"""Tests for Auto-Lab Sim-to-Real Studio 2D & 3D molecule structures and coverage."""

from __future__ import annotations

import math
from pathlib import Path
import re
import shutil
import subprocess
import tempfile

import pytest
from rdkit import Chem

from autolab.virtual_world.protocol_multiphysics_sim import simulate_all_protocols_catalog
from autolab.world_model.molecule_structures import (
    MACROMOLECULE_SPECS,
    SMALL_MOLECULE_SPECS,
    build_molecule_registry,
    resolve_protocol_molecules,
)

REPO_ROOT = Path(__file__).resolve().parents[1]


def test_all_small_molecules_rdkit_valid_2d_and_3d() -> None:
    reg = build_molecule_registry()
    mols = reg["molecules"]

    assert len(mols) == len(SMALL_MOLECULE_SPECS) + len(MACROMOLECULE_SPECS)

    for mol_id, spec in SMALL_MOLECULE_SPECS.items():
        entry = mols[mol_id]
        assert entry["schematic_3d"] is False
        assert entry["smiles"], f"{mol_id} missing canonical SMILES"
        rdkit_mol = Chem.MolFromSmiles(entry["smiles"])
        assert rdkit_mol is not None, f"{mol_id} failed RDKit SMILES parse: {entry['smiles']}"
        assert entry["mw"] > 0.0
        assert entry["formula"]
        assert "<svg" in entry["svg_2d"] and "</svg>" in entry["svg_2d"]

        atoms = entry["struct_3d"]["atoms"]
        bonds = entry["struct_3d"]["bonds"]
        assert len(atoms) >= 1
        for el, x, y, z in atoms:
            assert isinstance(el, str) and len(el) >= 1
            assert all(math.isfinite(v) for v in (x, y, z))
        for i, j, order in bonds:
            assert 0 <= i < len(atoms)
            assert 0 <= j < len(atoms)
            assert order in (1, 2, 3, 4)

        if len(atoms) > 1:
            xs = [a[1] for a in atoms]
            ys = [a[2] for a in atoms]
            zs = [a[3] for a in atoms]
            span = (max(xs) - min(xs)) + (max(ys) - min(ys)) + (max(zs) - min(zs))
            assert span >= 0.5, f"{mol_id} has degenerate 3D span {span}"


def test_all_macromolecules_tagged_schematic_with_2d_and_3d() -> None:
    reg = build_molecule_registry()
    mols = reg["molecules"]

    for mol_id in MACROMOLECULE_SPECS:
        entry = mols[mol_id]
        assert entry["schematic_3d"] is True
        assert entry["smiles"] == ""
        assert "<svg" in entry["svg_2d"] and "</svg>" in entry["svg_2d"]
        atoms = entry["struct_3d"]["atoms"]
        bonds = entry["struct_3d"]["bonds"]
        assert len(atoms) >= 8
        assert len(bonds) >= 8


def test_100_percent_protocol_molecule_coverage() -> None:
    reg = build_molecule_registry()
    catalog = simulate_all_protocols_catalog(mc_trials=2, seed=2026)
    protocols = catalog["protocols"]
    assert len(protocols) == 55

    for proto in protocols:
        resolved = resolve_protocol_molecules(proto, reg)
        assert len(resolved) >= 1, f"Protocol {proto['protocol_id']} resolved 0 molecules"
        for item in resolved:
            mol_id = item["id"]
            assert mol_id in reg["molecules"]
            mol = reg["molecules"][mol_id]
            assert "<svg" in mol["svg_2d"]
            assert len(mol["struct_3d"]["atoms"]) >= 1

        for step in proto.get("raw_steps", []):
            src = str(step.get("source", "") or "")
            if src.startswith("reservoir:") and proto["protocol_id"] not in reg["generic_protocol_map"]:
                assert src in reg["reservoir_map"], f"Unmapped reservoir {src} in {proto['protocol_id']}"


def test_built_studio_html_has_molecules_2d_3d_and_valid_js() -> None:
    site_html = (REPO_ROOT / "site" / "sim" / "index.html").read_text(encoding="utf-8")
    docs_html = (REPO_ROOT / "docs" / "sim_studio" / "index.html").read_text(encoding="utf-8")
    assert site_html == docs_html

    for token in (
        '"molecule_registry"',
        'data-tab="molecules"',
        'id="molCardsGrid"',
        'id="molModal"',
        'drawMolecule3D',
        'mol-3d-canvas',
    ):
        assert token in site_html, f"Missing expected Studio token: {token}"

    if shutil.which("node"):
        scripts = re.findall(r"<script(?:\s[^>]*)?>([\s\S]*?)<\/script>", site_html)
        inline_js = [s for s in scripts if s.strip() and "const LEDGER =" not in s]
        assert inline_js
        for js in inline_js:
            with tempfile.NamedTemporaryFile("w", suffix=".js", delete=False) as tf:
                tf.write(js)
                tmp = tf.name
            try:
                proc = subprocess.run(["node", "--check", tmp], capture_output=True, text=True, check=False)
                assert proc.returncode == 0, f"Studio JS syntax error:\n{proc.stderr}"
            finally:
                Path(tmp).unlink(missing_ok=True)
