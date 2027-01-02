"""Physics stack hook tests."""

from __future__ import annotations

import sqlite3

import pytest

from autolab.generalization.physics_hooks import (
    CachedElectronicProxy,
    DurablePhysicsCache,
    PhysicsRegistry,
    ProtocolContinuumProxy,
    Scale,
    SignalStatus,
    ValidityEnvelope,
    canonical_structure_key,
    default_registry,
)
from autolab.virtual_world import protocol_multiphysics_sim as sim


def test_registry_dispatch_and_scales():
    reg = default_registry()
    assert set(reg.ids(Scale.CONTINUUM)) == {
        "continuum.antoine_water_psat",
        "continuum.arrhenius_enzyme_rate",
        "continuum.protocol_multiphysics",
        "continuum.well_evaporation_rate",
    }
    with pytest.raises(ValueError):
        reg.register(ProtocolContinuumProxy())


def test_wired_proxies_equal_direct_simulator_calls():
    reg = default_registry()
    for temp in (4.0, 25.0, 37.0, 95.0):
        s = reg.evaluate("continuum.antoine_water_psat", {"temp_c": temp})
        assert s.status is SignalStatus.OK
        assert s.value == pytest.approx(sim.antoine_psat_pa(temp), rel=0, abs=0)
    s = reg.evaluate("continuum.well_evaporation_rate", {"temp_c": 37.0, "well_vol_ul": 50.0, "rh": 0.5, "plate_format": 384})
    assert s.value == sim.compute_evaporation_rate_ul_s(37.0, well_vol_ul=50.0, plate_format=384, rh=0.5)
    s = reg.evaluate("continuum.arrhenius_enzyme_rate", {"temp_c": 55.0})
    assert s.value == sim.arrhenius_enzyme_rate(55.0)


def test_protocol_continuum_proxy_matches_direct_simulation():
    reg = default_registry()
    catalog = {p.protocol_id: p for p in sim.load_all_autolab_protocols()}
    pid = "twins/bca_protein_assay"
    assert pid in catalog
    direct = sim.simulate_protocol_multiphysics(catalog[pid], mc_trials=8, seed=2026)
    s = reg.evaluate("continuum.protocol_multiphysics", {"protocol_id": pid, "metric": "total_evap_loss_pct"})
    assert s.status is SignalStatus.OK
    assert s.value == float(direct.total_evap_loss_pct)
    missing = reg.evaluate("continuum.protocol_multiphysics", {"protocol_id": "no/such", "metric": "total_evap_loss_pct"})
    assert missing.status is SignalStatus.UNAVAILABLE and missing.value is None


@pytest.mark.parametrize(
    "proxy,query",
    [
        ("continuum.antoine_water_psat", {"temp_c": 150.0}),
        ("continuum.antoine_water_psat", {"temp_c": -5.0}),
        ("continuum.well_evaporation_rate", {"temp_c": 37.0, "plate_format": 12}),
        ("continuum.arrhenius_enzyme_rate", {"temp_c": 120.0}),
        ("continuum.antoine_water_psat", {}),
    ],
)
def test_out_of_envelope_queries_are_flagged(proxy, query):
    s = default_registry().evaluate(proxy, query)
    assert s.status is SignalStatus.OUT_OF_ENVELOPE
    assert s.in_envelope is False
    assert not s.usable
    assert s.envelope_violations


def test_antoine_out_of_envelope_returns_no_extrapolated_value():
    s = default_registry().evaluate("continuum.antoine_water_psat", {"temp_c": 150.0})
    assert s.value is None


def test_missing_proxy_is_unavailable_without_value():
    s = default_registry().evaluate("mesoscale.kmc", {"temp_c": 25.0})
    assert s.status is SignalStatus.UNAVAILABLE
    assert s.value is None and s.scale is None


def test_proxy_exception_is_an_error_not_a_value():
    class Broken:
        proxy_id = "latent.broken"
        scale = Scale.LATENT
        envelope = ValidityEnvelope()

        def evaluate(self, query):
            raise RuntimeError("boom")

    reg = PhysicsRegistry()
    reg.register(Broken())
    s = reg.evaluate("latent.broken", {})
    assert s.status is SignalStatus.ERROR and s.value is None


def test_cache_persists_across_reopen_and_canonicalizes_key(tmp_path):
    path = tmp_path / "dft.sqlite"
    cache = DurablePhysicsCache(path)
    cache.put("C(C)O", "b3lyp", {"value": -154.25}, unit="hartree", uncertainty=0.001, provenance="offline")
    cache.close()
    reopened = DurablePhysicsCache(path)
    s = reopened.get("OCC", "b3lyp")
    assert s.status is SignalStatus.OK
    assert s.value == -154.25 and s.unit == "hartree" and s.uncertainty == 0.001
    assert canonical_structure_key("C(C)O") == canonical_structure_key("OCC")
    assert reopened.count() == 1


def test_cache_miss_never_computes_and_is_unavailable(tmp_path):
    cache = DurablePhysicsCache(tmp_path / "dft.sqlite")
    proxy = CachedElectronicProxy(cache, "b3lyp")
    reg = PhysicsRegistry()
    reg.register(proxy)
    s = reg.evaluate(proxy.proxy_id, {"smiles": "c1ccccc1"})
    assert s.status is SignalStatus.UNAVAILABLE and s.value is None
    assert cache.count() == 0


@pytest.mark.parametrize("column,value", [("payload", '{"values":{"value":1.0},"unit":"hartree","uncertainty":null}'), ("provenance", "forged")])
def test_cache_tampering_is_detected(tmp_path, column, value):
    path = tmp_path / "dft.sqlite"
    cache = DurablePhysicsCache(path)
    cache.put("CCO", "b3lyp", {"value": -154.25}, unit="hartree", provenance="offline")
    cache.close()
    con = sqlite3.connect(path)
    con.execute(f"UPDATE records SET {column} = ?", (value,))
    con.commit()
    con.close()
    s = DurablePhysicsCache(path).get("CCO", "b3lyp")
    assert s.status is SignalStatus.ERROR
    assert s.value is None
    assert "integrity" in s.detail


def test_cache_get_and_cached_proxy_enforce_stored_validity_envelope(tmp_path):
    # Bug 6 regression: stored per-record ValidityEnvelope must be checked on cache hit.
    path = tmp_path / "dft_env.sqlite"
    cache = DurablePhysicsCache(path)
    env = ValidityEnvelope(
        ranges={"temp_c": (0.0, 50.0)},
        allowed={"solvent": ("water", "dmso")},
        required=("temp_c",),
    )
    cache.put("CCO", "b3lyp", {"value": -154.25}, unit="hartree", envelope=env, provenance="offline")
    cache.close()

    reopened = DurablePhysicsCache(path)
    ok = reopened.get("OCC", "b3lyp", {"temp_c": 25.0, "solvent": "water"})
    assert ok.status is SignalStatus.OK and ok.in_envelope is True and ok.value == -154.25

    ooe = reopened.get("OCC", "b3lyp", {"temp_c": 9999.0, "solvent": "water"})
    assert ooe.status is SignalStatus.OUT_OF_ENVELOPE
    assert ooe.in_envelope is False
    assert ooe.value is None
    assert not ooe.usable
    assert ooe.envelope_violations

    missing_req = reopened.get("OCC", "b3lyp")
    assert missing_req.status is SignalStatus.OUT_OF_ENVELOPE
    assert missing_req.in_envelope is False and missing_req.value is None

    proxy = CachedElectronicProxy(reopened, "b3lyp")
    reg = PhysicsRegistry()
    reg.register(proxy)
    s_proxy = reg.evaluate(proxy.proxy_id, {"smiles": "OCC", "temp_c": 9999.0})
    assert s_proxy.status is SignalStatus.OUT_OF_ENVELOPE
    assert s_proxy.in_envelope is False
    assert s_proxy.value is None


def test_envelope_rejects_bool_and_registry_short_circuits_and_checks_uncertainty():
    env = ValidityEnvelope(ranges={"temp_c": (0.0, 100.0)}, allowed={"plate_format": (1, 96)})
    assert env.violations({"temp_c": True})
    assert env.violations({"plate_format": True})

    called = [0]

    class ExpensiveProxy:
        proxy_id = "continuum.expensive"
        scale = Scale.CONTINUUM
        envelope = ValidityEnvelope(ranges={"temp_c": (0.0, 95.0)}, required=("temp_c",))

        def evaluate(self, query):
            called[0] += 1
            return default_registry().evaluate("continuum.arrhenius_enzyme_rate", query)

    reg = PhysicsRegistry()
    reg.register(ExpensiveProxy())
    s_ooe = reg.evaluate("continuum.expensive", {"temp_c": 200.0})
    assert s_ooe.status is SignalStatus.OUT_OF_ENVELOPE and s_ooe.value is None
    assert called[0] == 0

    # EvaporationRateProxy & ArrheniusEnzymeRateProxy must never return extrapolated values out of envelope.
    for pid, q in (
        ("continuum.well_evaporation_rate", {"temp_c": 250.0}),
        ("continuum.arrhenius_enzyme_rate", {"temp_c": 250.0}),
    ):
        sig = default_registry().evaluate(pid, q)
        assert sig.status is SignalStatus.OUT_OF_ENVELOPE and sig.value is None

    class BadUncertaintyProxy:
        proxy_id = "latent.bad_unc"
        scale = Scale.LATENT
        envelope = ValidityEnvelope()

        def evaluate(self, query):
            from autolab.generalization.physics_hooks import ProxySignal

            return ProxySignal(self.proxy_id, self.scale, SignalStatus.OK, 1.0, "1", -0.5, True, "test")

    reg.register(BadUncertaintyProxy())
    s_unc = reg.evaluate("latent.bad_unc", {})
    assert s_unc.status is SignalStatus.ERROR and s_unc.value is None
