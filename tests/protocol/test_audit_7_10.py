"""Comprehensive audit regression tests for Issues #7, #8, #9, and #10."""

from __future__ import annotations

from pathlib import Path

import pytest

from autolab.protocol import units
from autolab.protocol.schema import (
    Quantity,
    Uncertainty,
)

ROOT = Path(__file__).resolve().parents[2]


# ==============================================================================
# Issue #7: Dedup misses repeated reactions and cross-source duplicates
# ==============================================================================












# ==============================================================================
# Issue #8: Keep eval_only benchmark items out of RAG exports and keep canaries
# ==============================================================================






# ==============================================================================
# Issue #9: Fix unit alias collisions: U, mS, mHz and d map to wrong units
# ==============================================================================


@pytest.mark.parametrize(
    "raw,expected",
    [
        ("U", "[U]"),
        ("[U]", "[U]"),
        ("enzyme unit", "[U]"),
        ("enzyme units", "[U]"),
        ("U/mL", "[U]/mL"),
        ("U/L", "[U]/L"),
        ("u", "g/mol"),
        ("Da", "g/mol"),
        ("dalton", "g/mol"),
        ("DALTONS", "g/mol"),
        ("kDa", "kg/mol"),
        ("mS", "mS"),
        ("millisiemens", "mS"),
        ("ms", "ms"),
        ("millisecond", "ms"),
        ("MILLISECONDS", "ms"),
        ("MS", "MS"),
        ("S", "S"),
        ("s", "s"),
        ("uS", "uS"),
        ("us", "us"),
        ("mHz", "mHz"),
        ("millihertz", "mHz"),
        ("MHz", "MHz"),
        ("megahertz", "MHz"),
        ("Hz", "Hz"),
        ("kHz", "kHz"),
        ("GHz", "GHz"),
        ("d", "d"),
        ("day", "d"),
        ("DAYS", "d"),
        ("D", "[D]"),
        ("debye", "[D]"),
        ("Debye", "[D]"),
        ("mW", "mW"),
        ("MW", "MW"),
        ("W", "W"),
        ("Pa", "Pa"),
        ("mPa", "mPa"),
        ("kPa", "kPa"),
        ("MPa", "MPa"),
    ],
)
def test_issue9_case_sensitive_unit_symbols(raw, expected):
    code = units.to_code(raw)
    assert code == expected
    assert units.is_known(code)


@pytest.mark.parametrize("ambiguous", ["da", "mhz", "Ms", "mw", "w", "ms/cm"])
def test_issue9_ambiguous_wrong_case_rejected_in_strict_mode(ambiguous):
    with pytest.raises(units.UnitError):
        units.to_code(ambiguous, strict=True)


def test_issue9_day_conversions_and_convert_quantity_unit_error():
    assert units.to_code("mHz") != "MHz"
    assert units.convert(2, "d", "s") == 172800
    assert units.convert(2, "d", "h") == 48
    assert units.convert(36, "h", "d") == pytest.approx(1.5)
    assert units.convert(1.5, "S", "mS") == pytest.approx(1500.0)
    assert units.convert(2.0, "Hz", "mHz") == pytest.approx(2000.0)

    q_none_with_unc = Quantity(
        value=None,
        unit="g",
        uncertainty=Uncertainty(kind="std", std=0.05),
    )
    with pytest.raises(units.UnitError):
        units.convert_quantity(q_none_with_unc, "mg")

    q_none_no_unc = Quantity(value=None, unit="eV")
    with pytest.raises(units.UnitError):
        units.convert_quantity(q_none_no_unc, "uL")


# ==============================================================================
# Issue #10: Close validation holes: unsealed records, force arrays, element symbols
# ==============================================================================




