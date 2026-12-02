"""Round 11 unit tests for FastProtocolTwinVerifier and ProtocolSequenceTransformerVerifier."""

from __future__ import annotations

from pathlib import Path
import random
from typing import Any

import pytest


from autolab.rehearsal.twins.baseline import FastProtocolTwinVerifier, predict_record, predict_records_batch
from autolab.rehearsal.twins.baseline import predict_error, predict_multi_errors, predict_order
from autolab.rehearsal.twins.dependencies import find_dependencies, find_order_violations
import autolab.rehearsal.twins.fast_twin as fast_twin_mod
from autolab.rehearsal.twins.injectors import generate_dataset, inject_k_errors, make_ordering_record
from autolab.rehearsal.twins.schema import (
    IncubateStep,
    MixStep,
    ReadStep,
    TransferStep,
    WashStep,
    load_protocol,
)

REPO_ROOT = Path(__file__).resolve().parents[2]
EXAMPLES_DIR = REPO_ROOT / "examples" / "twins"


def test_fast_protocol_twin_compiler_integer_slot_indexing() -> None:
    steps = [
        TransferStep("reservoir:coat_ab", "Plate2:a01", 100.0, "uL"),
        TransferStep("reservoir:coat_ab", "Plate2:B02", 100.0, "uL"),
        IncubateStep(temperature=37.0, time=30.0, time_unit="min", plate="plate2"),
        WashStep(plate="plate2", volume=300.0, cycles=3, unit="uL"),
        TransferStep("stock:tmb_substrate", "A1", 100.0, "uL"),
        TransferStep("stock:stop_h2so4", "A1", 50.0, "uL"),
        MixStep(well="plate2:A1", volume=80.0, cycles=5, unit="uL"),
        ReadStep(plate="plate2", mode="absorbance", wavelength=450),
    ]
    verifier = FastProtocolTwinVerifier()
    cp = verifier.compile_protocol(steps)

    # Bare well 'A1' binds to unique explicit plate 'plate2' -> 'plate2:A1' (well slot 0)
    assert cp.default_plate == "plate2"
    assert list(cp.plate_names) == ["plate2"]
    assert list(cp.well_names) == ["plate2:A1", "plate2:B2"]
    assert list(cp.reagent_names) == [
        "reservoir:coat_ab",
        "stock:tmb_substrate",
        "stock:stop_h2so4",
    ]
    # Stage barriers at incubate (idx 2), whole-plate wash (idx 3), and read (idx 7)
    assert list(cp.stage_ids) == [0, 0, 0, 1, 2, 2, 2, 2]
    assert cp.plate_well_masks[0] == 0b11

    verdict = verifier.verify_protocol(steps)
    assert verdict == predict_error(steps, use_fastpath=False)
    assert verdict["label"] == "clean"


def test_fast_twin_100_percent_exact_parity_across_twins_saboteurs_and_malformed(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    protocols = [load_protocol(p) for p in sorted(EXAMPLES_DIR.glob("*.json"))]
    records = generate_dataset(
        protocols,
        n_twins=8,
        seed=7,
        n_clean=1,
        n_ordering=3,
        include_saboteurs=True,
    )
    rng = random.Random(19)
    for proto in protocols:
        records.append(inject_k_errors(proto, k=2, rng=rng).to_dict())
        records.append(inject_k_errors(proto, k=3, rng=rng).to_dict())

    # Include malformed schema step dictionaries and custom edge cases
    malformed_cases: list[list[Any]] = [
        [
            {"type": "transfer", "source": "reservoir:a", "dest": "plate1:A1", "volume": 0},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {
                "type": "transfer",
                "source": "reservoir:a",
                "dest": "plate1:A1",
                "volume": 50,
                "unit": "L",
            },
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "transfer", "source": "A1", "dest": "plate1:a01", "volume": 50, "unit": "uL"},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "incubate", "plate": "plate1", "temperature": -300, "time": 10},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {
                "type": "incubate",
                "plate": "plate1",
                "temperature": 37,
                "time": 10,
                "time_unit": "hours",
            },
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "wash", "well": "reservoir:bad", "volume": 200, "cycles": 2, "unit": "uL"},
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
        ],
        [
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": None},
        ],
        [
            {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 2500},
        ],
    ]
    for idx, bad_steps in enumerate(malformed_cases):
        records.append(
            {
                "id": f"malformed:{idx}",
                "protocol_id": f"malformed_p{idx}",
                "task": "error_detection",
                "corrupted_steps": bad_steps,
            }
        )
        records.append(
            {
                "id": f"malformed_multi:{idx}",
                "protocol_id": f"malformed_p{idx}",
                "task": "multi_error_detection",
                "corrupted_steps": bad_steps,
            }
        )

    verifier = FastProtocolTwinVerifier()
    ref_preds = [predict_record(r, use_fastpath=False) for r in records]
    fast_preds = verifier.verify_batch(records)
    batch_helper_preds = predict_records_batch(records, use_fastpath=True)
    assert fast_preds == ref_preds
    assert batch_helper_preds == ref_preds

    # Verify custom max_incubate_min parity
    custom_steps = [
        {"type": "transfer", "source": "reservoir:buf", "dest": "plate1:A1", "volume": 100},
        {"type": "incubate", "plate": "plate1", "temperature": 37, "time": 240, "time_unit": "min"},
        {"type": "read", "plate": "plate1", "mode": "absorbance", "wavelength": 450},
    ]
    assert verifier.verify_protocol(custom_steps, max_incubate_min=180.0) == predict_error(
        custom_steps, max_incubate_min=180.0, use_fastpath=False
    )
    assert verifier.verify_multi_errors(
        custom_steps, max_incubate_min=180.0
    ) == predict_multi_errors(custom_steps, max_incubate_min=180.0, use_fastpath=False)

    # Verify stdlib-only execution when torch is absent
    monkeypatch.setattr(fast_twin_mod, "torch", None)
    stdlib_verifier = FastProtocolTwinVerifier(use_vectorized_tensor_bounds=True)
    assert stdlib_verifier.verify_batch(records[:60]) == ref_preds[:60]


def test_fast_dependencies_and_order_violations_parity() -> None:
    rng = random.Random(101)
    for path in sorted(EXAMPLES_DIR.glob("*.json")):
        proto = load_protocol(path)
        assert find_order_violations(proto.steps, use_fastpath=True) == find_order_violations(
            proto.steps, use_fastpath=False
        )
        deps = find_dependencies(proto.steps)
        assert all(u < v for u, v in deps)

        steps_list = list(proto.steps)
        if len(steps_list) >= 3:
            for _ in range(4):
                mut = list(steps_list)
                i, j = rng.sample(range(len(mut)), 2)
                mut[i], mut[j] = mut[j], mut[i]
                assert find_order_violations(mut, use_fastpath=True) == find_order_violations(
                    mut, use_fastpath=False
                )
                assert find_order_violations(
                    mut, include_uninitialized=True, use_fastpath=True
                ) == find_order_violations(mut, include_uninitialized=True, use_fastpath=False)

        rec = make_ordering_record(proto, rng)
        assert predict_order(rec.shuffled_steps, use_fastpath=True) == predict_order(
            rec.shuffled_steps, use_fastpath=False
        )




