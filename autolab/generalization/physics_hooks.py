"""Multi-scale physics stack hooks.

The reasoning layer reads physics through proxies. A proxy is a cheap or cached
model of one scale of the multi-scale stack:

    electronic  DFT (cache-first; expensive calculations run offline)
    atomistic   polarizable force field, molecular dynamics, learned surrogates
    mesoscale   kinetic Monte Carlo
    device      pseudo-two-dimensional battery/device models
    continuum   protocol multiphysics simulation
    latent      learned latent dynamics

Contract
    Every proxy declares its scale, cost class, and validity envelope. A query
    returns a ProxySignal with the value, an uncertainty band when the proxy has
    one, provenance, and an in-envelope flag. A query outside the envelope is
    returned with status OUT_OF_ENVELOPE and is never silently extrapolated into
    an in-envelope answer. A proxy that is not registered, or that cannot produce
    a result, returns UNAVAILABLE with no value. A proxy never certifies safety;
    certification belongs to the solvers and the safety gate.

The continuum proxies in this module call the existing protocol multiphysics
simulator directly, so their values are the simulator's values.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
import hashlib
import json
import math
import os
from pathlib import Path
import sqlite3
import tempfile
from typing import Any, Callable, Mapping, Protocol


class Scale(str, Enum):
    ELECTRONIC = "electronic"
    ATOMISTIC = "atomistic"
    MESOSCALE = "mesoscale"
    DEVICE = "device"
    CONTINUUM = "continuum"
    LATENT = "latent"


class CostClass(str, Enum):
    CLOSED_FORM = "closed_form"
    CACHED = "cached"
    SIMULATION = "simulation"
    EXPENSIVE_OFFLINE = "expensive_offline"


class SignalStatus(str, Enum):
    OK = "ok"
    OUT_OF_ENVELOPE = "out_of_envelope"
    UNAVAILABLE = "unavailable"
    ERROR = "error"


@dataclass(frozen=True)
class ValidityEnvelope:
    """Axis-aligned validity ranges. Axes absent from the envelope are unconstrained."""

    ranges: Mapping[str, tuple[float, float]] = field(default_factory=dict)
    allowed: Mapping[str, tuple[Any, ...]] = field(default_factory=dict)
    required: tuple[str, ...] = ()

    def violations(self, query: Mapping[str, Any]) -> tuple[str, ...]:
        out: list[str] = []
        for axis in self.required:
            if axis not in query:
                out.append(f"missing axis {axis}")
        for axis, (lo, hi) in self.ranges.items():
            if axis not in query:
                continue
            try:
                v = float(query[axis])
            except (TypeError, ValueError):
                out.append(f"non-numeric axis {axis}")
                continue
            if not math.isfinite(v) or v < lo or v > hi:
                out.append(f"{axis}={query[axis]} outside [{lo}, {hi}]")
        for axis, choices in self.allowed.items():
            if axis in query and query[axis] not in choices:
                out.append(f"{axis}={query[axis]!r} not in {tuple(choices)!r}")
        return tuple(out)


@dataclass(frozen=True)
class ProxySignal:
    proxy_id: str
    scale: Scale | None
    status: SignalStatus
    value: float | None
    unit: str
    uncertainty: float | None
    in_envelope: bool
    provenance: str
    detail: str = ""
    envelope_violations: tuple[str, ...] = ()

    @property
    def usable(self) -> bool:
        return self.status is SignalStatus.OK and self.in_envelope and self.value is not None


class PhysicsProxy(Protocol):
    proxy_id: str
    scale: Scale | None
    cost: CostClass
    envelope: ValidityEnvelope

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal: ...


def _unavailable(proxy_id: str, scale: Scale, detail: str) -> ProxySignal:
    return ProxySignal(proxy_id, scale, SignalStatus.UNAVAILABLE, None, "", None, False, "none", detail)


class PhysicsRegistry:
    """Registry of physics proxies keyed by proxy id."""

    def __init__(self) -> None:
        self._proxies: dict[str, PhysicsProxy] = {}

    def register(self, proxy: PhysicsProxy) -> None:
        if not getattr(proxy, "proxy_id", ""):
            raise ValueError("proxy must declare a proxy_id")
        if proxy.proxy_id in self._proxies:
            raise ValueError(f"proxy {proxy.proxy_id!r} already registered")
        self._proxies[proxy.proxy_id] = proxy

    def ids(self, scale: Scale | None = None) -> tuple[str, ...]:
        return tuple(sorted(k for k, p in self._proxies.items() if scale is None or p.scale is scale))

    def evaluate(self, proxy_id: str, query: Mapping[str, Any]) -> ProxySignal:
        proxy = self._proxies.get(proxy_id)
        if proxy is None:
            return ProxySignal(proxy_id, None, SignalStatus.UNAVAILABLE, None, "", None, False, "none", "proxy not registered")
        if not isinstance(query, Mapping):
            return ProxySignal(proxy_id, proxy.scale, SignalStatus.ERROR, None, "", None, False, "none", "query must be a mapping")
        violations = proxy.envelope.violations(query)
        try:
            signal = proxy.evaluate(query)
        except Exception as exc:  # fail closed: an exception is never a value
            if violations:
                return ProxySignal(proxy_id, proxy.scale, SignalStatus.OUT_OF_ENVELOPE, None, "", None, False, "none",
                                   f"query outside declared validity envelope ({type(exc).__name__})", violations)
            return ProxySignal(proxy_id, proxy.scale, SignalStatus.ERROR, None, "", None, False, "none", f"{type(exc).__name__}: {exc}")
        if not isinstance(signal, ProxySignal):
            return ProxySignal(proxy_id, proxy.scale, SignalStatus.ERROR, None, "", None, False, "none", "proxy returned a non-signal")
        if signal.value is not None and not math.isfinite(float(signal.value)):
            return ProxySignal(proxy_id, proxy.scale, SignalStatus.ERROR, None, signal.unit, None, False, signal.provenance, "non-finite value")
        if violations and signal.status is SignalStatus.OK:
            return ProxySignal(
                signal.proxy_id,
                signal.scale,
                SignalStatus.OUT_OF_ENVELOPE,
                signal.value,
                signal.unit,
                signal.uncertainty,
                False,
                signal.provenance,
                "query outside declared validity envelope",
                violations,
            )
        if violations:
            return ProxySignal(**{**signal.__dict__, "in_envelope": False, "envelope_violations": violations})
        return signal


# ---------------------------------------------------------------------------
# Closed-form continuum proxies wired to the protocol multiphysics simulator
# ---------------------------------------------------------------------------


class AntoineVaporPressureProxy:
    """Water saturation vapor pressure from the simulator's Antoine correlation (1..100 C)."""

    proxy_id = "continuum.antoine_water_psat"
    scale = Scale.CONTINUUM
    cost = CostClass.CLOSED_FORM
    envelope = ValidityEnvelope(ranges={"temp_c": (1.0, 100.0)}, required=("temp_c",))

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal:
        from autolab.virtual_world.protocol_multiphysics_sim import antoine_psat_pa

        t = float(query["temp_c"])
        if not (1.0 <= t <= 100.0):
            return ProxySignal(self.proxy_id, self.scale, SignalStatus.OUT_OF_ENVELOPE, None, "Pa", None, False,
                               "protocol_multiphysics_sim.antoine_psat_pa", "Antoine fit is stated for 1..100 C")
        return ProxySignal(self.proxy_id, self.scale, SignalStatus.OK, float(antoine_psat_pa(t)), "Pa", None, True,
                           "protocol_multiphysics_sim.antoine_psat_pa")


class EvaporationRateProxy:
    """Well evaporation rate from the simulator's Fickian headspace model."""

    proxy_id = "continuum.well_evaporation_rate"
    scale = Scale.CONTINUUM
    cost = CostClass.CLOSED_FORM
    envelope = ValidityEnvelope(
        ranges={"temp_c": (1.0, 100.0), "well_vol_ul": (1.0, 400.0), "rh": (0.0, 1.0)},
        allowed={"plate_format": (96, 384)},
        required=("temp_c",),
    )

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal:
        from autolab.virtual_world.protocol_multiphysics_sim import compute_evaporation_rate_ul_s

        value = compute_evaporation_rate_ul_s(
            float(query["temp_c"]),
            well_vol_ul=float(query.get("well_vol_ul", 100.0)),
            plate_format=int(query.get("plate_format", 96)),
            rh=float(query.get("rh", 0.72)),
            sealed=bool(query.get("sealed", False)),
        )
        return ProxySignal(self.proxy_id, self.scale, SignalStatus.OK, float(value), "uL/s", None, True,
                           "protocol_multiphysics_sim.compute_evaporation_rate_ul_s")


class ArrheniusEnzymeRateProxy:
    """Relative enzyme rate: Arrhenius activation folded with thermal denaturation."""

    proxy_id = "continuum.arrhenius_enzyme_rate"
    scale = Scale.CONTINUUM
    cost = CostClass.CLOSED_FORM
    envelope = ValidityEnvelope(ranges={"temp_c": (0.0, 95.0)}, required=("temp_c",))

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal:
        from autolab.virtual_world.protocol_multiphysics_sim import arrhenius_enzyme_rate

        value = arrhenius_enzyme_rate(
            float(query["temp_c"]),
            t_opt_c=float(query.get("t_opt_c", 37.0)),
            t_melt_c=float(query.get("t_melt_c", 62.0)),
        )
        return ProxySignal(self.proxy_id, self.scale, SignalStatus.OK, float(value), "relative_rate", None, True,
                           "protocol_multiphysics_sim.arrhenius_enzyme_rate")


class ProtocolContinuumProxy:
    """Full continuum protocol simulation, returning one named metric with its Monte Carlo band.

    The query names a protocol from the repository catalog by protocol_id and a metric
    field of ProtocolSimulationResult. The band is the spread reported by the simulator
    where the result exposes one; otherwise uncertainty is None.
    """

    proxy_id = "continuum.protocol_multiphysics"
    scale = Scale.CONTINUUM
    cost = CostClass.SIMULATION
    metrics = (
        "total_evap_loss_pct",
        "replicate_cv_pct",
        "assay_z_prime",
        "thermal_equilibration_lag_s",
        "peak_slosh_eta_over_headspace",
    )
    envelope = ValidityEnvelope(allowed={"metric": metrics}, required=("protocol_id", "metric"))

    def __init__(self, loader: Callable[[], list[Any]] | None = None) -> None:
        self._loader = loader
        self._catalog: dict[str, Any] | None = None

    def _protocols(self) -> dict[str, Any]:
        if self._catalog is None:
            if self._loader is None:
                from autolab.virtual_world.protocol_multiphysics_sim import load_all_autolab_protocols

                loader = load_all_autolab_protocols
            else:
                loader = self._loader
            self._catalog = {p.protocol_id: p for p in loader()}
        return self._catalog

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal:
        from autolab.virtual_world.protocol_multiphysics_sim import simulate_protocol_multiphysics

        pid = query.get("protocol_id")
        metric = query.get("metric")
        catalog = self._protocols()
        if pid not in catalog:
            return _unavailable(self.proxy_id, self.scale, f"unknown protocol_id {pid!r}")
        if metric not in self.metrics:
            return _unavailable(self.proxy_id, self.scale, f"unsupported metric {metric!r}")
        result = simulate_protocol_multiphysics(
            catalog[pid], mc_trials=int(query.get("mc_trials", 8)), seed=int(query.get("seed", 2026))
        )
        value = float(getattr(result, metric))
        return ProxySignal(self.proxy_id, self.scale, SignalStatus.OK, value, metric, None, True,
                           f"protocol_multiphysics_sim.simulate_protocol_multiphysics:{pid}")


# ---------------------------------------------------------------------------
# Durable cache for expensive offline results (DFT and similar)
# ---------------------------------------------------------------------------

_CACHE_SCHEMA = "autolab.physics_cache/v1"


def canonical_structure_key(smiles: str) -> str:
    """Canonical isomeric SMILES, so the same structure always maps to one key."""
    from rdkit import Chem

    mol = Chem.MolFromSmiles(smiles) if isinstance(smiles, str) else None
    if mol is None:
        raise ValueError(f"cannot canonicalize structure {smiles!r}")
    return Chem.MolToSmiles(mol, canonical=True, isomericSmiles=True)


def _record_digest(key: str, method: str, payload: str, envelope: str = "", provenance: str = "") -> str:
    h = hashlib.sha256()
    for part in (_CACHE_SCHEMA, key, method, payload, envelope, provenance):
        h.update(part.encode("utf-8"))
        h.update(b"\x00")
    return h.hexdigest()


class DurablePhysicsCache:
    """SQLite-backed cache of expensive results keyed by canonical structure and method.

    Reads never trigger a computation. Each record stores a SHA-256 digest over its
    key, method, and payload; a record whose digest does not match is reported as
    corrupt and is not returned as a value. Writes are committed before returning.
    """

    def __init__(self, path: str | os.PathLike[str]) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._conn = sqlite3.connect(str(self.path))
        self._conn.execute("PRAGMA journal_mode=WAL")
        self._conn.execute("PRAGMA synchronous=FULL")
        self._conn.execute(
            "CREATE TABLE IF NOT EXISTS records ("
            "structure_key TEXT NOT NULL, method TEXT NOT NULL, payload TEXT NOT NULL, "
            "digest TEXT NOT NULL, envelope TEXT NOT NULL, provenance TEXT NOT NULL, "
            "PRIMARY KEY (structure_key, method))"
        )
        self._conn.commit()

    def close(self) -> None:
        self._conn.close()

    def put(
        self,
        smiles: str,
        method: str,
        values: Mapping[str, float],
        *,
        unit: str,
        uncertainty: float | None = None,
        envelope: ValidityEnvelope | None = None,
        provenance: str,
    ) -> str:
        key = canonical_structure_key(smiles)
        if not method or not provenance:
            raise ValueError("method and provenance are required")
        clean = {str(k): float(v) for k, v in values.items()}
        if not clean or not all(math.isfinite(v) for v in clean.values()):
            raise ValueError("values must be a non-empty mapping of finite numbers")
        if uncertainty is not None and (not math.isfinite(float(uncertainty)) or float(uncertainty) < 0):
            raise ValueError("uncertainty must be a finite non-negative number")
        payload = json.dumps(
            {"values": clean, "unit": str(unit), "uncertainty": None if uncertainty is None else float(uncertainty)},
            sort_keys=True,
            separators=(",", ":"),
        )
        env = json.dumps(
            {"ranges": dict((envelope or ValidityEnvelope()).ranges), "allowed": {k: list(v) for k, v in (envelope or ValidityEnvelope()).allowed.items()}},
            sort_keys=True,
        )
        digest = _record_digest(key, method, payload, env, provenance)
        with self._conn:
            self._conn.execute(
                "INSERT OR REPLACE INTO records VALUES (?, ?, ?, ?, ?, ?)",
                (key, method, payload, digest, env, provenance),
            )
        return digest

    def get(self, smiles: str, method: str) -> ProxySignal:
        proxy_id = f"cache.{method}"
        try:
            key = canonical_structure_key(smiles)
        except ValueError as exc:
            return _unavailable(proxy_id, Scale.ELECTRONIC, str(exc))
        row = self._conn.execute(
            "SELECT payload, digest, provenance, envelope FROM records WHERE structure_key = ? AND method = ?", (key, method)
        ).fetchone()
        if row is None:
            return _unavailable(proxy_id, Scale.ELECTRONIC, "no cached result; reads never trigger computation")
        payload, digest, provenance, env = row
        if _record_digest(key, method, payload, env, provenance) != digest:
            return ProxySignal(proxy_id, Scale.ELECTRONIC, SignalStatus.ERROR, None, "", None, False, provenance,
                               "cache integrity check failed")
        record = json.loads(payload)
        values = record["values"]
        primary = values.get("value")
        if primary is None and len(values) == 1:
            primary = next(iter(values.values()))
        if primary is None:
            return ProxySignal(proxy_id, Scale.ELECTRONIC, SignalStatus.ERROR, None, "", None, False, provenance,
                               "cached record has no primary value")
        return ProxySignal(proxy_id, Scale.ELECTRONIC, SignalStatus.OK, float(primary), str(record["unit"]),
                           None if record["uncertainty"] is None else float(record["uncertainty"]), True,
                           f"cache:{provenance}")

    def count(self) -> int:
        return int(self._conn.execute("SELECT COUNT(*) FROM records").fetchone()[0])


class CachedElectronicProxy:
    """DFT proxy that only reads a durable cache. A miss is UNAVAILABLE."""

    scale = Scale.ELECTRONIC
    cost = CostClass.CACHED

    def __init__(self, cache: DurablePhysicsCache, method: str, envelope: ValidityEnvelope | None = None) -> None:
        self.cache = cache
        self.method = method
        self.proxy_id = f"electronic.dft_cache.{method}"
        self.envelope = envelope or ValidityEnvelope()

    def evaluate(self, query: Mapping[str, Any]) -> ProxySignal:
        smiles = query.get("smiles")
        if not isinstance(smiles, str):
            return _unavailable(self.proxy_id, self.scale, "query needs a smiles string")
        sig = self.cache.get(smiles, self.method)
        return ProxySignal(**{**sig.__dict__, "proxy_id": self.proxy_id})


def default_registry(cache: DurablePhysicsCache | None = None, dft_method: str = "b3lyp-def2svp") -> PhysicsRegistry:
    reg = PhysicsRegistry()
    reg.register(AntoineVaporPressureProxy())
    reg.register(EvaporationRateProxy())
    reg.register(ArrheniusEnzymeRateProxy())
    reg.register(ProtocolContinuumProxy())
    if cache is not None:
        reg.register(CachedElectronicProxy(cache, dft_method))
    return reg


def temporary_cache_path() -> Path:
    return Path(tempfile.mkdtemp(prefix="physics_cache_")) / "cache.sqlite"


__all__ = [
    "AntoineVaporPressureProxy",
    "ArrheniusEnzymeRateProxy",
    "CachedElectronicProxy",
    "CostClass",
    "DurablePhysicsCache",
    "EvaporationRateProxy",
    "PhysicsRegistry",
    "ProtocolContinuumProxy",
    "ProxySignal",
    "Scale",
    "SignalStatus",
    "ValidityEnvelope",
    "canonical_structure_key",
    "default_registry",
]
