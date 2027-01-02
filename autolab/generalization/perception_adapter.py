"""ATOM-style molecular perception adapter with 3D rotary position encoding.

The adapter turns a 3D molecular structure into atom tokens that a language model
interface can consume. It is an interface layer: it does not modify or retrain any
language model.

One atom, one token
    Each atom carries invariant scalar features (atomic number, formal charge,
    hybridization, partial charge, aromaticity, hydrogen count, ring membership) and a
    3D position as geometric payload. Atom order is fixed by the RDKit canonical rank,
    which makes the tokenization deterministic; permutation equivariance is a separate
    property and is tested independently.

3D-RoPE
    Queries and keys are rotated by position-dependent angles along each Cartesian
    axis. Because a rotation by angle a_i followed by the inverse rotation by a_j is a
    rotation by a_i - a_j, the attention logit between atoms i and j depends on the
    displacement x_i - x_j and not on absolute positions, so it is invariant to
    translations. It is not invariant to rotations of the coordinate frame, because the
    axes are fixed; rotation invariance of the adapter output is obtained by the
    equivariant message-passing trunk below, whose messages use only distances and
    rotation-equivariant direction features.

Hybrid trunk
    An invariant scalar path carries distances and radial basis features. An
    equivariant vector path carries direction vectors. Scalar outputs are invariant to
    rotations, translations, and (for the distance-based channels) reflections.
    Vector outputs are equivariant to rotations and reflections. A chirality channel
    uses the pseudoscalar triple product of neighbour direction vectors, which changes
    sign under reflection, so enantiomers are distinguished.

Only invariant scalars and the norms of equivariant vectors are written to the
language-facing token features; the equivariant vectors are exposed separately for
downstream geometric heads.
"""

from __future__ import annotations

from dataclasses import dataclass
import math

import numpy as np

ADAPTER_SCHEMA = "autolab.perception_adapter/v1"

HYBRIDIZATIONS = ("S", "SP", "SP2", "SP3", "SP3D", "SP3D2", "UNSPECIFIED")


class AdapterInputError(ValueError):
    """The adapter input is malformed."""


@dataclass(frozen=True)
class Molecule3D:
    """A molecule with invariant atom features and 3D coordinates (angstrom)."""

    atomic_numbers: np.ndarray  # (n,)
    formal_charges: np.ndarray  # (n,)
    hybridization: np.ndarray  # (n,) index into HYBRIDIZATIONS
    partial_charges: np.ndarray  # (n,)
    aromatic: np.ndarray  # (n,) 0/1
    total_hs: np.ndarray  # (n,)
    in_ring: np.ndarray  # (n,) 0/1
    positions: np.ndarray  # (n, 3)
    bonds: np.ndarray  # (m, 3): i, j, bond order
    canonical_rank: np.ndarray  # (n,) position of each input atom in canonical order
    cip: np.ndarray  # (n,) 0 none, 1 R, 2 S, 3 other stereo descriptor
    smiles: str

    @property
    def n_atoms(self) -> int:
        return int(self.positions.shape[0])


def molecule_from_smiles(smiles: str, *, seed: int = 0xC0FFEE, add_hydrogens: bool = False) -> Molecule3D:
    """Build a Molecule3D from SMILES with a seeded ETKDGv3 embedding and MMFF optimization."""
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if not isinstance(smiles, str) or not smiles.strip():
        raise AdapterInputError("smiles must be a non-empty string")
    mol = Chem.MolFromSmiles(smiles)
    if mol is None:
        raise AdapterInputError(f"RDKit cannot parse SMILES {smiles!r}")
    if add_hydrogens:
        mol = Chem.AddHs(mol)
    params = AllChem.ETKDGv3()
    params.randomSeed = int(seed)
    if AllChem.EmbedMolecule(mol, params) != 0:
        raise AdapterInputError(f"3D embedding failed for {smiles!r}")
    try:
        AllChem.MMFFOptimizeMolecule(mol, maxIters=500)
    except Exception:
        pass
    return molecule_from_rdkit(mol)


def molecule_from_rdkit(mol) -> Molecule3D:
    from rdkit import Chem
    from rdkit.Chem import AllChem

    if mol.GetNumConformers() == 0:
        raise AdapterInputError("molecule has no 3D conformer")
    conf = mol.GetConformer()
    n = mol.GetNumAtoms()
    charged = Chem.Mol(mol)
    AllChem.ComputeGasteigerCharges(charged)
    partial = []
    for a in charged.GetAtoms():
        v = a.GetDoubleProp("_GasteigerCharge") if a.HasProp("_GasteigerCharge") else 0.0
        partial.append(v if math.isfinite(v) else 0.0)
    hyb = []
    for a in mol.GetAtoms():
        name = str(a.GetHybridization()).replace(".", "")
        hyb.append(HYBRIDIZATIONS.index(name) if name in HYBRIDIZATIONS else HYBRIDIZATIONS.index("UNSPECIFIED"))
    bonds = [(b.GetBeginAtomIdx(), b.GetEndAtomIdx(), float(b.GetBondTypeAsDouble())) for b in mol.GetBonds()]
    ranks = list(Chem.CanonicalRankAtoms(mol, breakTies=True))
    order = np.argsort(np.asarray(ranks), kind="stable")
    canonical_rank = np.empty(n, dtype=int)
    canonical_rank[order] = np.arange(n)
    cip = np.zeros(n)
    Chem.AssignStereochemistry(mol, cleanIt=True, force=True)
    for a in mol.GetAtoms():
        if a.HasProp("_CIPCode"):
            code = a.GetProp("_CIPCode")
            cip[a.GetIdx()] = {"R": 1.0, "S": 2.0}.get(code, 3.0)
    return Molecule3D(
        atomic_numbers=np.asarray([a.GetAtomicNum() for a in mol.GetAtoms()], dtype=float),
        formal_charges=np.asarray([a.GetFormalCharge() for a in mol.GetAtoms()], dtype=float),
        hybridization=np.asarray(hyb, dtype=int),
        partial_charges=np.asarray(partial, dtype=float),
        aromatic=np.asarray([1.0 if a.GetIsAromatic() else 0.0 for a in mol.GetAtoms()]),
        total_hs=np.asarray([a.GetTotalNumHs() for a in mol.GetAtoms()], dtype=float),
        in_ring=np.asarray([1.0 if a.IsInRing() else 0.0 for a in mol.GetAtoms()]),
        positions=np.asarray(conf.GetPositions(), dtype=float).reshape(n, 3),
        bonds=np.asarray(bonds, dtype=float).reshape(len(bonds), 3),
        canonical_rank=canonical_rank,
        cip=cip,
        smiles=Chem.MolToSmiles(mol),
    )


def with_positions(mol: Molecule3D, positions: np.ndarray) -> Molecule3D:
    pos = np.asarray(positions, dtype=float)
    if pos.shape != mol.positions.shape:
        raise AdapterInputError("positions shape mismatch")
    return Molecule3D(**{**mol.__dict__, "positions": pos})


def _reorder(mol: Molecule3D, idx: np.ndarray) -> Molecule3D:
    remap = np.empty(mol.n_atoms, dtype=int)
    remap[idx] = np.arange(mol.n_atoms)
    bonds = mol.bonds.copy()
    if len(bonds):
        bonds[:, 0] = remap[bonds[:, 0].astype(int)]
        bonds[:, 1] = remap[bonds[:, 1].astype(int)]
    return Molecule3D(
        atomic_numbers=mol.atomic_numbers[idx],
        formal_charges=mol.formal_charges[idx],
        hybridization=mol.hybridization[idx],
        partial_charges=mol.partial_charges[idx],
        aromatic=mol.aromatic[idx],
        total_hs=mol.total_hs[idx],
        in_ring=mol.in_ring[idx],
        positions=mol.positions[idx],
        bonds=bonds,
        canonical_rank=mol.canonical_rank[idx],
        cip=mol.cip[idx],
        smiles=mol.smiles,
    )


def canonical_order(mol: Molecule3D) -> Molecule3D:
    """Reorder atoms by canonical rank."""
    return _reorder(mol, np.argsort(mol.canonical_rank, kind="stable"))


def permute_atoms(mol: Molecule3D, perm: np.ndarray) -> Molecule3D:
    """Return the molecule with atoms reordered as perm (new index k is old index perm[k])."""
    perm = np.asarray(perm, dtype=int)
    if sorted(perm.tolist()) != list(range(mol.n_atoms)):
        raise AdapterInputError("perm must be a permutation")
    return _reorder(mol, perm)


# ---------------------------------------------------------------------------
# Atom features (invariant scalars)
# ---------------------------------------------------------------------------

CIP_CLASSES = 4
N_SCALAR_FEATURES = 6 + len(HYBRIDIZATIONS) + CIP_CLASSES


def atom_scalar_features(mol: Molecule3D) -> np.ndarray:
    n = mol.n_atoms
    hyb = np.zeros((n, len(HYBRIDIZATIONS)))
    hyb[np.arange(n), mol.hybridization] = 1.0
    cip = np.zeros((n, CIP_CLASSES))
    cip[np.arange(n), mol.cip.astype(int)] = 1.0
    return np.concatenate(
        [
            (mol.atomic_numbers / 10.0)[:, None],
            mol.formal_charges[:, None],
            mol.partial_charges[:, None],
            mol.aromatic[:, None],
            (mol.total_hs / 4.0)[:, None],
            mol.in_ring[:, None],
            hyb,
            cip,
        ],
        axis=1,
    )


# ---------------------------------------------------------------------------
# 3D rotary position encoding
# ---------------------------------------------------------------------------


class Rotary3D:
    """Axis-wise rotary encoding over 3D coordinates.

    The head dimension is split into three axis blocks (x, y, z), each holding
    pairs_per_axis rotary pairs. Pair p of axis a rotates by angle
    coord[a] * base ** (-p / pairs_per_axis) * scale.
    """

    def __init__(self, pairs_per_axis: int = 4, base: float = 100.0, coord_scale: float = 1.0) -> None:
        if pairs_per_axis < 1:
            raise ValueError("pairs_per_axis must be >= 1")
        self.pairs_per_axis = int(pairs_per_axis)
        self.base = float(base)
        self.coord_scale = float(coord_scale)
        self.freqs = self.base ** (-np.arange(self.pairs_per_axis) / self.pairs_per_axis)

    @property
    def dim(self) -> int:
        return 6 * self.pairs_per_axis

    def angles(self, positions: np.ndarray) -> np.ndarray:
        pos = np.asarray(positions, dtype=float)
        if pos.ndim != 2 or pos.shape[1] != 3:
            raise AdapterInputError("positions must have shape (n, 3)")
        ang = pos[:, :, None] * self.coord_scale * self.freqs[None, None, :]
        return ang.reshape(pos.shape[0], 3 * self.pairs_per_axis)

    def rotate(self, x: np.ndarray, positions: np.ndarray) -> np.ndarray:
        """Apply the rotary encoding to vectors x of shape (n, dim) or (n, heads, dim)."""
        x = np.asarray(x, dtype=float)
        ang = self.angles(positions)
        if x.shape[-1] != self.dim:
            raise AdapterInputError(f"feature dim {x.shape[-1]} != rotary dim {self.dim}")
        if x.ndim == 3:
            ang = ang[:, None, :]
        x1 = x[..., 0::2]
        x2 = x[..., 1::2]
        c, s = np.cos(ang), np.sin(ang)
        out = np.empty_like(x)
        out[..., 0::2] = x1 * c - x2 * s
        out[..., 1::2] = x1 * s + x2 * c
        return out


def rope_attention_logits(q: np.ndarray, k: np.ndarray, positions: np.ndarray, rope: Rotary3D) -> np.ndarray:
    """Scaled dot-product logits between 3D-RoPE encoded queries and keys, shape (n, n)."""
    qr = rope.rotate(q, positions)
    kr = rope.rotate(k, positions)
    return qr @ kr.T / math.sqrt(q.shape[-1])


# ---------------------------------------------------------------------------
# Hybrid equivariant trunk
# ---------------------------------------------------------------------------

N_RBF = 16
RBF_CUTOFF = 6.0


def _rbf(d: np.ndarray) -> np.ndarray:
    centers = np.linspace(0.0, RBF_CUTOFF, N_RBF)
    width = centers[1] - centers[0]
    env = np.where(d < RBF_CUTOFF, 0.5 * (np.cos(np.pi * d / RBF_CUTOFF) + 1.0), 0.0)
    return np.exp(-((d[..., None] - centers) ** 2) / (2 * width * width)) * env[..., None]


@dataclass(frozen=True)
class AdapterOutput:
    """Output contract of the perception adapter.

    atom_tokens: (n, token_dim) language-facing invariant features, in input atom order.
    scalar_features: (n, s) invariant per-atom scalars from the trunk.
    vector_features: (n, v, 3) equivariant per-atom vectors.
    chirality: (n,) reflection-odd pseudoscalar per atom.
    rope_keys: (n, rope_dim) 3D-RoPE encoded keys for geometry-aware cross attention.
    canonical_rank: (n,) canonical rank of each atom.
    """

    atom_tokens: np.ndarray
    scalar_features: np.ndarray
    vector_features: np.ndarray
    chirality: np.ndarray
    rope_keys: np.ndarray
    canonical_rank: np.ndarray
    schema: str = ADAPTER_SCHEMA


class PerceptionAdapter:
    """Fixed-weight (seeded) equivariant message passing with a 3D-RoPE geometry encoding.

    Weights are deterministic functions of a seed. They define the interface; training
    the interface on structure-text pairs is a separate step and is not done here.
    """

    def __init__(self, *, hidden: int = 16, layers: int = 3, seed: int = 7, rope: Rotary3D | None = None) -> None:
        self.hidden = int(hidden)
        self.layers = int(layers)
        self.rope = rope or Rotary3D()
        rng = np.random.default_rng(seed)
        h = self.hidden
        self.w_embed = rng.normal(0, 1 / math.sqrt(N_SCALAR_FEATURES), (N_SCALAR_FEATURES, h))
        self.w_msg = [rng.normal(0, 1 / math.sqrt(N_RBF + h), (N_RBF + h, h)) for _ in range(self.layers)]
        self.w_upd = [rng.normal(0, 1 / math.sqrt(2 * h), (2 * h, h)) for _ in range(self.layers)]
        self.w_vec = [rng.normal(0, 1 / math.sqrt(N_RBF + h), (N_RBF + h, 3)) for _ in range(self.layers)]
        self.w_chi = rng.normal(0, 1.0, (h,))
        self.w_key = rng.normal(0, 1 / math.sqrt(h), (h, self.rope.dim))

    def forward(self, mol: Molecule3D) -> AdapterOutput:
        if not isinstance(mol, Molecule3D) or mol.n_atoms == 0:
            raise AdapterInputError("expected a non-empty Molecule3D")
        pos = mol.positions
        if not np.all(np.isfinite(pos)):
            raise AdapterInputError("non-finite coordinates")
        n = mol.n_atoms
        disp = pos[None, :, :] - pos[:, None, :]  # disp[i, j] = x_j - x_i
        dist = np.linalg.norm(disp, axis=-1)
        rbf = _rbf(dist)
        adj = np.zeros((n, n))
        for i, j, order in mol.bonds:
            adj[int(i), int(j)] = adj[int(j), int(i)] = order
        bonded = adj > 0
        spatial = (dist < RBF_CUTOFF) & ~np.eye(n, dtype=bool)
        neigh = bonded | spatial

        s = np.tanh(atom_scalar_features(mol) @ self.w_embed)
        vec = np.zeros((n, 3, 3))  # (atom, channel, xyz)
        for layer in range(self.layers):
            msg_in = np.concatenate([rbf, np.broadcast_to(s[None, :, :], (n, n, self.hidden))], axis=-1)
            m = np.tanh(msg_in @ self.w_msg[layer]) * neigh[..., None]
            agg = m.sum(axis=1) / np.maximum(neigh.sum(axis=1, keepdims=True), 1.0)
            s = np.tanh(np.concatenate([s, agg], axis=-1) @ self.w_upd[layer])
            coeff = np.tanh(msg_in @ self.w_vec[layer]) * neigh[..., None]  # (i, j, 3)
            unit = disp / np.maximum(dist, 1e-12)[..., None]
            for c in range(3):
                vec[:, c, :] += (coeff[..., c][..., None] * unit).sum(axis=1)

        # Chirality: sum over neighbour triples of the signed volume, weighted by scalars.
        chi = np.zeros(n)
        for i in range(n):
            nb = sorted((j for j in range(n) if bonded[i, j]), key=lambda j: int(mol.canonical_rank[j]))
            if len(nb) < 3:
                continue
            acc = 0.0
            for a in range(len(nb)):
                for b in range(a + 1, len(nb)):
                    for c in range(b + 1, len(nb)):
                        va, vb, vc = disp[i, nb[a]], disp[i, nb[b]], disp[i, nb[c]]
                        w = (1.0 + s[nb[a]] @ self.w_chi / self.hidden) * (1.0 + 0.5 * adj[i, nb[a]])
                        w *= (1.0 + s[nb[b]] @ self.w_chi / self.hidden) * (1.0 + 0.3 * adj[i, nb[b]])
                        w *= (1.0 + s[nb[c]] @ self.w_chi / self.hidden) * (1.0 + 0.1 * adj[i, nb[c]])
                        acc += w * float(np.dot(va, np.cross(vb, vc)))
            chi[i] = acc

        vec_norms = np.linalg.norm(vec, axis=-1)
        tokens = np.concatenate(
            [atom_scalar_features(mol), s, vec_norms, np.abs(chi)[:, None], chi[:, None] ** 2], axis=1
        )
        keys = self.rope.rotate(s @ self.w_key, pos)
        return AdapterOutput(
            atom_tokens=tokens,
            scalar_features=s,
            vector_features=vec,
            chirality=chi,
            rope_keys=keys,
            canonical_rank=mol.canonical_rank.copy(),
        )


__all__ = [
    "ADAPTER_SCHEMA",
    "AdapterInputError",
    "AdapterOutput",
    "Molecule3D",
    "PerceptionAdapter",
    "Rotary3D",
    "atom_scalar_features",
    "canonical_order",
    "molecule_from_rdkit",
    "molecule_from_smiles",
    "permute_atoms",
    "rope_attention_logits",
    "with_positions",
]
