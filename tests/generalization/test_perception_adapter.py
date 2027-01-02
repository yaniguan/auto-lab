"""Correctness properties of the ATOM-style 3D-RoPE perception adapter."""

from __future__ import annotations

import numpy as np
import pytest

from autolab.generalization.perception_adapter import (
    AdapterInputError,
    PerceptionAdapter,
    Rotary3D,
    canonical_order,
    molecule_from_smiles,
    permute_atoms,
    rope_attention_logits,
    with_positions,
)

TOL = 1e-5
SMILES = ["C[C@H](N)C(=O)O", "CC(=O)Oc1ccccc1C(=O)O", "OC[C@H]1OC(O)[C@H](O)[C@@H](O)[C@@H]1O"]


def _rotation(seed: int, *, reflection: bool = False) -> np.ndarray:
    rng = np.random.default_rng(seed)
    q, r = np.linalg.qr(rng.normal(size=(3, 3)))
    q = q * np.sign(np.diag(r))
    if np.linalg.det(q) < 0:
        q[:, 0] *= -1
    if reflection:
        q[:, 0] *= -1
    return q


def _rel(a: np.ndarray, b: np.ndarray) -> float:
    return float(np.max(np.abs(a - b)) / max(1.0, float(np.max(np.abs(b)))))


@pytest.fixture(scope="module")
def adapter() -> PerceptionAdapter:
    return PerceptionAdapter()


@pytest.mark.parametrize("smiles", SMILES)
def test_rotation_invariance_of_scalars_and_equivariance_of_vectors(adapter, smiles):
    mol = molecule_from_smiles(smiles)
    base = adapter.forward(mol)
    for seed in range(5):
        q = _rotation(seed)
        rot = adapter.forward(with_positions(mol, mol.positions @ q.T + np.array([1.5, -2.0, 0.7])))
        assert _rel(rot.scalar_features, base.scalar_features) < TOL
        assert _rel(rot.atom_tokens, base.atom_tokens) < TOL
        assert _rel(rot.chirality, base.chirality) < TOL
        assert _rel(rot.vector_features, base.vector_features @ q.T) < TOL


@pytest.mark.parametrize("smiles", SMILES)
def test_translation_invariance_of_all_outputs(adapter, smiles):
    mol = molecule_from_smiles(smiles)
    base = adapter.forward(mol)
    moved = adapter.forward(with_positions(mol, mol.positions + np.array([100.0, -50.0, 3.0])))
    assert _rel(moved.atom_tokens, base.atom_tokens) < TOL
    assert _rel(moved.vector_features, base.vector_features) < TOL
    assert _rel(moved.chirality, base.chirality) < TOL


def test_reflection_flips_chirality_and_leaves_parity_even_tokens_unchanged(adapter):
    mol = molecule_from_smiles("C[C@H](N)C(=O)O")
    base = adapter.forward(mol)
    mirrored_pos = mol.positions.copy()
    mirrored_pos[:, 2] *= -1.0
    mirrored = adapter.forward(with_positions(mol, mirrored_pos))
    assert _rel(mirrored.atom_tokens, base.atom_tokens) < TOL
    assert _rel(mirrored.vector_features, base.vector_features * np.array([1.0, 1.0, -1.0])) < TOL
    stereo = np.abs(base.chirality) > 1e-6
    assert stereo.any()
    assert np.allclose(mirrored.chirality[stereo], -base.chirality[stereo], rtol=TOL, atol=TOL)


@pytest.mark.parametrize(
    "pair",
    [("C[C@H](N)C(=O)O", "C[C@@H](N)C(=O)O"), ("C[C@H](O)CC", "C[C@@H](O)CC")],
)
def test_enantiomers_are_not_collapsed(adapter, pair):
    a = molecule_from_smiles(pair[0])
    b = molecule_from_smiles(pair[1])
    oa, ob = adapter.forward(a), adapter.forward(b)
    # CIP labels are invariant stereochemical descriptors carried in the language-facing tokens.
    assert not np.array_equal(a.cip, b.cip)
    assert np.max(np.abs(oa.atom_tokens - ob.atom_tokens)) > 1e-3
    # The geometric pseudoscalar has opposite sign at the stereocenter for the mirrored geometry.
    mirror = b.positions.copy()
    mirror[:, 0] *= -1.0
    om = adapter.forward(with_positions(b, mirror))
    center = int(np.argmax(np.abs(oa.chirality)))
    assert abs(oa.chirality[center]) > 1e-3
    assert np.sign(om.chirality[center]) == -np.sign(oa.chirality[center]) or abs(
        np.sign(ob.chirality[center]) + np.sign(oa.chirality[center])
    ) == 0


@pytest.mark.parametrize("smiles", SMILES)
def test_permutation_equivariance(adapter, smiles):
    mol = molecule_from_smiles(smiles)
    base = adapter.forward(mol)
    rng = np.random.default_rng(3)
    for _ in range(4):
        perm = rng.permutation(mol.n_atoms)
        out = adapter.forward(permute_atoms(mol, perm))
        assert _rel(out.atom_tokens, base.atom_tokens[perm]) < TOL
        assert _rel(out.vector_features, base.vector_features[perm]) < TOL
        assert _rel(out.chirality, base.chirality[perm]) < TOL
        assert np.array_equal(out.canonical_rank, base.canonical_rank[perm])


@pytest.mark.parametrize("smiles", SMILES)
def test_canonical_order_ablation(adapter, smiles):
    mol = molecule_from_smiles(smiles)
    base = adapter.forward(mol)
    canon = canonical_order(mol)
    assert np.array_equal(canon.canonical_rank, np.arange(mol.n_atoms))
    out = adapter.forward(canon)
    rank = mol.canonical_rank
    assert _rel(out.atom_tokens[rank], base.atom_tokens) < TOL
    assert _rel(out.chirality[rank], base.chirality) < TOL
    shuffled = permute_atoms(mol, np.random.default_rng(11).permutation(mol.n_atoms))
    again = adapter.forward(canonical_order(shuffled))
    assert _rel(again.atom_tokens, out.atom_tokens) < TOL


def test_rope_logits_depend_on_relative_displacement_only():
    mol = molecule_from_smiles(SMILES[1])
    rope = Rotary3D()
    rng = np.random.default_rng(5)
    q = rng.normal(size=(mol.n_atoms, rope.dim))
    k = rng.normal(size=(mol.n_atoms, rope.dim))
    logits = rope_attention_logits(q, k, mol.positions, rope)
    shifted = rope_attention_logits(q, k, mol.positions + np.array([7.0, 3.0, -9.0]), rope)
    assert np.max(np.abs(logits - shifted)) < 1e-10
    # Explicit relative form: rotate the query by the displacement against an unrotated key.
    disp = mol.positions[:, None, :] - mol.positions[None, :, :]
    expected = np.empty_like(logits)
    for i in range(mol.n_atoms):
        for j in range(mol.n_atoms):
            qi = rope.rotate(q[i : i + 1], disp[i, j][None, :])
            expected[i, j] = float((qi @ k[j]).reshape(-1)[0]) / np.sqrt(rope.dim)
    assert np.max(np.abs(logits - expected)) < 1e-10


def test_axis_aligned_rope_is_not_rotation_invariant_and_this_is_documented():
    mol = molecule_from_smiles(SMILES[1])
    rope = Rotary3D()
    rng = np.random.default_rng(5)
    q = rng.normal(size=(mol.n_atoms, rope.dim))
    k = rng.normal(size=(mol.n_atoms, rope.dim))
    logits = rope_attention_logits(q, k, mol.positions, rope)
    rotated = rope_attention_logits(q, k, mol.positions @ _rotation(2).T, rope)
    assert np.max(np.abs(logits - rotated)) > 1e-3


def test_rope_rotation_is_orthogonal():
    rope = Rotary3D(pairs_per_axis=3)
    rng = np.random.default_rng(9)
    x = rng.normal(size=(6, rope.dim))
    pos = rng.normal(size=(6, 3))
    y = rope.rotate(x, pos)
    assert np.allclose(np.linalg.norm(x, axis=-1), np.linalg.norm(y, axis=-1))


def test_malformed_inputs_are_rejected(adapter):
    with pytest.raises(AdapterInputError):
        molecule_from_smiles("")
    with pytest.raises(AdapterInputError):
        molecule_from_smiles("not a smiles ][")
    mol = molecule_from_smiles("CCO")
    with pytest.raises(AdapterInputError):
        permute_atoms(mol, np.array([0, 0, 1]))
    bad = with_positions(mol, mol.positions.copy())
    bad.positions[0, 0] = np.nan
    with pytest.raises(AdapterInputError):
        adapter.forward(bad)


def test_determinism(adapter):
    a = adapter.forward(molecule_from_smiles("CCO"))
    b = adapter.forward(molecule_from_smiles("CCO"))
    assert np.array_equal(a.atom_tokens, b.atom_tokens)
    assert np.array_equal(a.rope_keys, b.rope_keys)
