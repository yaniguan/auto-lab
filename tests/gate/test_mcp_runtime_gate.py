"""Unit, adversarial, and CLI integration tests for `lab_verify.mcp_gate` (`lean-mcp/v1`)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import re
import subprocess
import sys

import pytest

REPO_ROOT = Path(__file__).resolve().parents[2]
SRC_DIR = REPO_ROOT / "src"
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))


from autolab.rehearsal.gate.mcp_gate import AUTH_MODE_ED25519, compute_protocol_sha256, ed25519_sign, ed25519_verify, generate_ed25519_keypair, sign_supervisor_cosignature

from autolab.rehearsal.gate.cli import LeanMcpGate, mint_mcp_envelope, verify_mcp_envelope

from tests._lean_receipts import (  # noqa: E402
    RECEIPT_PIP_MAX,
    RECEIPT_PIP_MIN,
    RECEIPT_STEPS,
    RECEIPT_WELLS,
    kernel_receipt,
)

from autolab.rehearsal.gate.mcp_gate import (  # noqa: E402
    _pure_ed25519_pubkey,
    _pure_ed25519_sign,
    _pure_ed25519_verify,
)

CJK_RE = re.compile(r"[\u3000-\u303f\u4e00-\u9fff\uff00-\uffef]")

SAMPLE_PROTOCOL_STEPS = [
    {"op": "pick_up_tip"},
    {"op": "aspirate", "loc": "res:1", "vol": 100.0},
    {"op": "dispense", "loc": "plate:A1", "vol": 100.0},
    {"op": "drop_tip"},
]

SAMPLE_OPENTRONS_PY = '''metadata = {
    "protocolName": "Routine Plate Transfer",
    "apiLevel": "2.16",
}


def run(protocol):
    plate = protocol.load_labware('corning_96_wellplate_360ul_flat', 1)
    reservoir = protocol.load_labware('nest_12_reservoir_15ml', 2)
    tips = protocol.load_labware('opentrons_96_tiprack_300ul', 4)
    pipette_left = protocol.load_instrument('p300_single_gen2', 'left', tip_racks=[tips])
    pipette_left.transfer(100, reservoir["A1"], plate["A1"], new_tip='once')
'''




def test_stale_epoch_replay_blocked_after_deck_mutation() -> None:
    gate = LeanMcpGate(secret_key="epoch-secret", initial_deck_epoch=3)
    env = gate.mint(SAMPLE_PROTOCOL_STEPS, nonce="epoch3-call", lean_kernel_receipt=kernel_receipt(SAMPLE_PROTOCOL_STEPS))

    first = gate.verify(env, actual_protocol=SAMPLE_PROTOCOL_STEPS, mutates_deck_state=True)
    assert first.passed is True
    assert gate.current_deck_epoch == 4

    # Replaying the epoch-3 token against updated deck epoch 4 must fail at mcp_epoch_freshness
    replay = gate.verify(env, actual_protocol=SAMPLE_PROTOCOL_STEPS)
    assert replay.passed is False
    assert replay.layer == "mcp_epoch_freshness"


def test_same_epoch_nonce_replay_blocked() -> None:
    gate = LeanMcpGate(secret_key="nonce-secret", initial_deck_epoch=1)
    env = gate.mint(
        SAMPLE_PROTOCOL_STEPS,
        nonce="single-use-nonce-77",
        lean_kernel_receipt=kernel_receipt(SAMPLE_PROTOCOL_STEPS),
    )

    ok = gate.verify(env, actual_protocol=SAMPLE_PROTOCOL_STEPS, mutates_deck_state=False)
    assert ok.passed is True
    assert gate.current_deck_epoch == 1
    assert "single-use-nonce-77" in gate.consumed_nonces

    dup = gate.verify(env, actual_protocol=SAMPLE_PROTOCOL_STEPS, mutates_deck_state=False)
    assert dup.passed is False
    assert dup.layer == "mcp_nonce_single_use"


def test_hmac_tampering_on_any_envelope_field_blocked() -> None:
    secret = "hmac-integrity-secret"
    env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        secret_key=secret,
        token_epoch=2,
        nonce="n-hmac",
        lean_kernel_receipt=kernel_receipt(SAMPLE_OPENTRONS_PY),
    )
    assert env.lean_proof_valid is True

    for field_name, forged_val in [
        ("token_epoch", 99),
        ("lean_proof_valid", False),
        ("human_supervisor_signed", True),
        ("envelope_bounds", {"deck_slots": [1, 2, 4], "max_transfer_ul": 999.0, "api_level": "2.16"}),
    ]:
        tampered = env.to_dict()
        tampered[field_name] = forged_val
        verdict = verify_mcp_envelope(tampered, secret_key=secret, current_deck_epoch=2)
        assert verdict.passed is False
        assert verdict.layer == "mcp_hmac_authentic"

    # Wrong secret key also fails HMAC check
    wrong_key = verify_mcp_envelope(env, secret_key="attacker-guessed-key", current_deck_epoch=2)
    assert wrong_key.passed is False
    assert wrong_key.layer == "mcp_hmac_authentic"


def test_payload_sha256_mismatch_blocks_post_verification_script_swap() -> None:
    secret = "payload-binding-secret"
    env = mint_mcp_envelope(SAMPLE_OPENTRONS_PY, secret_key=secret, token_epoch=1, nonce="bind-1")

    swapped_script = SAMPLE_OPENTRONS_PY.replace("transfer(100,", "transfer(250,")
    assert compute_protocol_sha256(swapped_script) != env.protocol_sha256

    verdict = verify_mcp_envelope(
        env,
        secret_key=secret,
        current_deck_epoch=1,
        actual_protocol=swapped_script,
    )
    assert verdict.passed is False
    assert verdict.layer == "mcp_payload_binding"


def test_unsigned_frontier_exception_denied_by_default() -> None:
    gate = LeanMcpGate(secret_key="frontier-secret", initial_deck_epoch=1)
    unsigned_frontier = gate.mint(
        SAMPLE_OPENTRONS_PY,
        nonce="frontier-raw",
        lean_proof_valid=False,
        is_frontier_exception=True,
        human_supervisor_signed=False,
    )
    verdict = gate.verify(unsigned_frontier, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert verdict.passed is False
    assert verdict.layer == "mcp_proof_or_cosigned_exception"
    assert len(gate.deferred_daytime_queue) == 0


def test_overnight_frontier_deferral_and_daytime_human_cosign_release() -> None:
    gate = LeanMcpGate(
        secret_key="overnight-secret",
        supervisor_secret_key="overnight-supervisor-secret",
        initial_deck_epoch=1,
    )

    # 1. 02:00 AM overnight: agent proposes an unsigned OOD frontier probe -> parked without crashing queue
    frontier_env = gate.mint(
        SAMPLE_OPENTRONS_PY,
        nonce="overnight-frontier-01",
        lean_proof_valid=False,
        is_frontier_exception=True,
        human_supervisor_signed=False,
    )
    deferred = gate.verify(
        frontier_env,
        actual_protocol=SAMPLE_OPENTRONS_PY,
        mutates_deck_state=True,
        defer_unsigned_frontier=True,
    )
    assert deferred.passed is False
    assert deferred.layer == "mcp_deferred_daytime_review"
    assert len(gate.deferred_daytime_queue) == 1
    assert gate.current_deck_epoch == 1  # Not executed yet, so deck state untouched

    # 2. 02:05 AM overnight: certified routine transfer continues autonomously (zero-click!) -> epoch 1 -> 2
    routine_env = gate.mint(
        SAMPLE_PROTOCOL_STEPS,
        nonce="overnight-routine-02",
        lean_kernel_receipt=kernel_receipt(SAMPLE_PROTOCOL_STEPS),
    )
    routine_ok = gate.verify(
        routine_env,
        actual_protocol=SAMPLE_PROTOCOL_STEPS,
        mutates_deck_state=True,
        defer_unsigned_frontier=True,
    )
    assert routine_ok.passed is True
    assert gate.current_deck_epoch == 2

    # 3. 09:00 AM daytime: human supervisor inspects current deck (epoch 2) and co-signs deferred call
    cosigned = gate.cosign_deferred_exception(
        "overnight-frontier-01",
        supervisor_id="dr_elena_rostova",
    )
    assert len(gate.deferred_daytime_queue) == 0
    assert cosigned.token_epoch == 2
    assert cosigned.human_supervisor_signed is True
    assert cosigned.human_supervisor_id == "dr_elena_rostova"

    released = gate.verify(
        cosigned,
        actual_protocol=SAMPLE_OPENTRONS_PY,
        mutates_deck_state=True,
    )
    assert released.passed is True
    assert gate.current_deck_epoch == 3


def test_malformed_schema_and_type_confusion_rejected() -> None:
    env = mint_mcp_envelope(SAMPLE_PROTOCOL_STEPS, secret_key="schema-sec", nonce="s1")
    base = env.to_dict()

    wrong_ver = {**base, "schema_version": "lean-mcp/v0"}
    assert verify_mcp_envelope(wrong_ver, secret_key="schema-sec").layer == "mcp_schema"

    bool_epoch = {**base, "token_epoch": True}
    assert verify_mcp_envelope(bool_epoch, secret_key="schema-sec").layer == "mcp_schema"

    missing_nonce = {k: v for k, v in base.items() if k != "nonce"}
    assert verify_mcp_envelope(missing_nonce, secret_key="schema-sec").layer == "mcp_schema"

    with pytest.raises(ValueError, match="supervisor_id"):
        LeanMcpGate(secret_key="schema-sec").cosign_deferred_exception(supervisor_id="   ")


def test_lean_kernel_check_fails_closed_when_binary_absent(tmp_path: Path) -> None:
    missing_bin = tmp_path / "nonexistent-autolab-lean"
    env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        secret_key="fallback-sec",
        token_epoch=5,
        lean_kernel_receipt=kernel_receipt(SAMPLE_OPENTRONS_PY),
    )

    v_missing = verify_mcp_envelope(
        env,
        secret_key="fallback-sec",
        current_deck_epoch=5,
        actual_protocol=SAMPLE_OPENTRONS_PY,
        check_lean_kernel=True,
        lean_kernel_bin=missing_bin,
    )
    assert v_missing.passed is False
    assert v_missing.layer == "mcp_lean_kernel"
    assert "not found" in v_missing.reason

    v_stale = verify_mcp_envelope(
        env,
        secret_key="fallback-sec",
        current_deck_epoch=6,
        actual_protocol=SAMPLE_OPENTRONS_PY,
        check_lean_kernel=True,
        lean_kernel_bin=missing_bin,
    )
    assert v_stale.passed is False
    assert v_stale.layer == "mcp_epoch_freshness"


def test_wire_compatibility_with_opentrons_executor() -> None:
    from autolab.hardware.opentrons.compiler import compile_file
    from autolab.hardware.opentrons.mcp_runtime import StepbotMcpExecutor

    shared_secret = "lab-verify-to-stepbot-e2e-key"
    compiled_py = compile_file(REPO_ROOT / "examples" / "opentrons" / "dilution_series.yaml")
    minted = mint_mcp_envelope(
        compiled_py,
        secret_key=shared_secret,
        token_epoch=1,
        nonce="lv-to-sb-1",
        lean_kernel_receipt=kernel_receipt(compiled_py),
    )
    assert "lean_kernel_receipt_sha256" in minted.to_dict()

    executor = StepbotMcpExecutor(secret_key=shared_secret, current_deck_epoch=1, use_mock=True)
    receipt = executor.dispatch(compiled_py, minted.to_dict())
    assert receipt["ok"] is True
    assert executor.current_deck_epoch == 2




def test_cli_flag_mode_and_subprocess_invocation(tmp_path: Path) -> None:
    proto_json = tmp_path / "bench_proto.json"
    proto_json.write_text(json.dumps(SAMPLE_PROTOCOL_STEPS), encoding="utf-8")
    env_file = tmp_path / "flag_env.json"
    kernel_receipt(SAMPLE_PROTOCOL_STEPS)  # skip (or fail) early when the Lean binary is absent
    rehearsal_json = tmp_path / "rehearsal.json"
    rehearsal_json.write_text(
        json.dumps(
            {
                "pip_min": RECEIPT_PIP_MIN,
                "pip_max": RECEIPT_PIP_MAX,
                "wells": list(RECEIPT_WELLS),
                "steps": [list(st) for st in RECEIPT_STEPS],
            }
        ),
        encoding="utf-8",
    )

    env_vars = {**os.environ, "PYTHONPATH": str(SRC_DIR), "LEAN_MCP_SECRET_KEY": "env-var-secret"}
    mint_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "autolab.rehearsal.gate.cli",
            "--mcp-mint",
            str(proto_json),
            "--mcp-epoch",
            "4",
            "--mcp-rehearsal",
            str(rehearsal_json),
            "--mcp-output",
            str(env_file),
        ],
        env=env_vars,
        capture_output=True,
        text=True,
        check=True,
    )
    assert mint_proc.returncode == 0
    assert env_file.exists()

    verify_proc = subprocess.run(
        [
            sys.executable,
            "-m",
            "autolab.rehearsal.gate.cli",
            "--mcp-verify",
            str(env_file),
            "--mcp-protocol",
            str(proto_json),
            "--mcp-epoch",
            "4",
            "--json",
        ],
        env=env_vars,
        capture_output=True,
        text=True,
        check=True,
    )
    assert json.loads(verify_proc.stdout)["passed"] is True


def test_issue_24_ed25519_pure_python_and_backend_bit_parity() -> None:
    seed = bytes.fromhex("9d61b19deffd5a60ba844af492ec2cc44449c5697b326919703bac031cae7f60")
    # RFC 8032 Section 7.1 Test Vector 1 (empty message)
    expected_pub_hex = "d75a980182b10ab7d54bfed3c964073a0ee172f3daa62325af021a68f707511a"
    expected_sig_hex = (
        "e5564300c360ac729086e2cc806e828a84877f1eb8e5d974d873e06522490155"
        "5fb8821590a33bacc61e39701cf9b46bd25bf5f0595bbe24655141438e7a100b"
    )
    pub = _pure_ed25519_pubkey(seed)
    sig = _pure_ed25519_sign(seed, b"")
    assert pub.hex() == expected_pub_hex
    assert sig.hex() == expected_sig_hex
    assert _pure_ed25519_verify(pub, b"", sig) is True
    assert ed25519_sign(seed, b"") == expected_sig_hex
    assert ed25519_verify(expected_pub_hex, b"", expected_sig_hex) is True
    assert ed25519_verify(expected_pub_hex, b"tampered", expected_sig_hex) is False


def test_issue_24_ed25519_role_separation_and_compromised_verifier() -> None:
    minter_priv, minter_pub = generate_ed25519_keypair()
    sup_priv, sup_pub = generate_ed25519_keypair()
    assert minter_pub != sup_pub

    # 1. Verifier-only hardware gate (e.g. stepbot) holds ONLY public keys -> cannot mint!
    verifier_gate = LeanMcpGate(
        auth_mode=AUTH_MODE_ED25519,
        minter_public_key=minter_pub,
        supervisor_public_key=sup_pub,
        initial_deck_epoch=1,
        check_lean_kernel=False,
    )
    with pytest.raises(PermissionError):
        verifier_gate.mint(SAMPLE_OPENTRONS_PY, nonce="compromised-verifier-attempt")

    # 2. Routine Ed25519 envelope signed by L4 minter private key passes public-key verifier
    routine_env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        minter_private_key=minter_priv,
        minter_key_id="l4-minter-k1",
        token_epoch=1,
        nonce="ed-routine-01",
        lean_kernel_receipt=kernel_receipt(SAMPLE_OPENTRONS_PY),
    )
    assert routine_env.auth_mode == AUTH_MODE_ED25519
    assert len(routine_env.minter_ed25519_sig) == 128
    v_routine = verifier_gate.verify(routine_env, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert v_routine.passed is True

    # 3. Autonomous minter CANNOT self-sign a frontier exception without supervisor private key
    with pytest.raises(PermissionError):
        mint_mcp_envelope(
            SAMPLE_OPENTRONS_PY,
            minter_private_key=minter_priv,
            token_epoch=1,
            nonce="ed-forged-frontier-1",
            is_frontier_exception=True,
            human_supervisor_signed=True,
            human_supervisor_id="forged_pi",
        )
    with pytest.raises(ValueError, match="distinct"):
        mint_mcp_envelope(
            SAMPLE_OPENTRONS_PY,
            minter_private_key=minter_priv,
            supervisor_private_key=minter_priv,
            token_epoch=1,
            nonce="ed-same-key-frontier",
            is_frontier_exception=True,
            human_supervisor_signed=True,
            human_supervisor_id="self_signed_agent",
        )

    # Even if minter manually signs bogus supervisor_ed25519_sig bytes with its own key, verifier blocks it!
    bogus_sup_sig = sign_supervisor_cosignature(
        minter_priv,
        nonce="ed-self-cosign",
        token_epoch=1,
        protocol_sha256=compute_protocol_sha256(SAMPLE_OPENTRONS_PY),
        envelope_bounds=routine_env.envelope_bounds,
    )
    forged_env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        minter_private_key=minter_priv,
        supervisor_ed25519_sig=bogus_sup_sig,
        token_epoch=1,
        nonce="ed-self-cosign",
        lean_proof_valid=False,
        is_frontier_exception=True,
        human_supervisor_signed=True,
        human_supervisor_id="forged_pi",
    )
    v_forged = verifier_gate.verify(forged_env, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert v_forged.passed is False
    assert v_forged.layer == "mcp_proof_or_cosigned_exception"

    # 4. Detached human supervisor Ed25519 signature under distinct sup_priv passes!
    valid_sup_sig = sign_supervisor_cosignature(
        sup_priv,
        nonce="ed-valid-cosign",
        token_epoch=1,
        protocol_sha256=compute_protocol_sha256(SAMPLE_OPENTRONS_PY),
        envelope_bounds=routine_env.envelope_bounds,
    )
    cosigned_env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        minter_private_key=minter_priv,
        supervisor_ed25519_sig=valid_sup_sig,
        supervisor_key_id="pi-yubikey-01",
        token_epoch=1,
        nonce="ed-valid-cosign",
        lean_proof_valid=False,
        is_frontier_exception=True,
        human_supervisor_signed=True,
        human_supervisor_id="dr_rostova",
    )
    v_cosigned = verifier_gate.verify(cosigned_env, actual_protocol=SAMPLE_OPENTRONS_PY)
    assert v_cosigned.passed is True


def test_issue_24_require_explicit_key_policy_and_default_wire_keys() -> None:
    # Default hmac-sha256 envelope keeps exact 11 keys for 100% stepbot wire compatibility
    default_env = mint_mcp_envelope(SAMPLE_OPENTRONS_PY, secret_key="explicit-prod-secret", token_epoch=1)
    assert set(default_env.to_dict().keys()) == {
        "schema_version",
        "tool_name",
        "protocol_sha256",
        "token_epoch",
        "nonce",
        "lean_proof_valid",
        "is_frontier_exception",
        "human_supervisor_signed",
        "human_supervisor_id",
        "envelope_bounds",
        "hmac_sha256",
    }

    # Strict key policy rejects DEFAULT_MCP_SECRET_KEY unless allow_insecure_dev_key=True
    with pytest.raises(ValueError, match="DEFAULT_MCP_SECRET_KEY"):
        mint_mcp_envelope(
            SAMPLE_OPENTRONS_PY,
            require_explicit_key=True,
            allow_insecure_dev_key=False,
        )
    dev_env = mint_mcp_envelope(
        SAMPLE_OPENTRONS_PY,
        require_explicit_key=True,
        allow_insecure_dev_key=True,
    )
    v_strict = verify_mcp_envelope(
        dev_env,
        require_explicit_key=True,
        allow_insecure_dev_key=False,
        check_lean_kernel=False,
    )
    assert v_strict.passed is False
    assert v_strict.layer == "mcp_hmac_authentic"




def test_issue_25_multiprocess_race_and_bounded_nonces(tmp_path: Path) -> None:
    state_file = tmp_path / "race_state.json"
    env_file = tmp_path / "race_env.json"
    proto_file = tmp_path / "race_proto.py"
    secret = "multiprocess-lock-secret"

    init_gate = LeanMcpGate(
        secret_key=secret,
        initial_deck_epoch=1,
        check_lean_kernel=False,
        state_path=state_file,
        max_consumed_nonces=5,
    )
    env = init_gate.mint(
        SAMPLE_OPENTRONS_PY, nonce="race-nonce-001", lean_kernel_receipt=kernel_receipt(SAMPLE_OPENTRONS_PY)
    )
    env_file.write_text(env.to_json(), encoding="utf-8")
    proto_file.write_text(SAMPLE_OPENTRONS_PY, encoding="utf-8")

    # Spawn 8 real concurrent Python processes without importing `tests.*` so macOS spawn
    # mode is immune to any unrelated `tests` package in site-packages.
    worker_code = (
        "import json, sys; from pathlib import Path; "
        "from autolab.rehearsal.gate.cli import LeanMcpGate; "
        "env_p, state_p, proto_p, secret = sys.argv[1:5]; "
        "gate = LeanMcpGate(secret_key=secret, initial_deck_epoch=1, check_lean_kernel=False, state_path=Path(state_p)); "
        "v = gate.verify(Path(env_p), actual_protocol=Path(proto_p).read_text(encoding='utf-8'), mutates_deck_state=True); "
        "print(json.dumps([v.passed, v.layer]))"
    )
    child_env = dict(os.environ)
    existing_pp = child_env.get("PYTHONPATH", "")
    child_env["PYTHONPATH"] = os.pathsep.join([str(REPO_ROOT)] + ([existing_pp] if existing_pp else []))
    procs = [
        subprocess.Popen(
            [sys.executable, "-c", worker_code, str(env_file), str(state_file), str(proto_file), secret],
            env=child_env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        )
        for _ in range(8)
    ]
    outcomes: list[tuple[bool, str | None]] = []
    for proc in procs:
        stdout, stderr = proc.communicate(timeout=30)
        assert proc.returncode == 0, stderr
        passed, layer = json.loads(stdout.strip().splitlines()[-1])
        outcomes.append((bool(passed), layer))

    wins = [ok for ok, _ in outcomes if ok]
    losses = [layer for ok, layer in outcomes if not ok]
    assert len(wins) == 1
    assert len(losses) == 7
    assert all(layer in ("mcp_nonce_single_use", "mcp_epoch_freshness") for layer in losses)

    # Verify bounded FIFO nonce eviction
    bounded_gate = LeanMcpGate(
        secret_key=secret,
        check_lean_kernel=False,
        state_path=state_file,
        max_consumed_nonces=5,
    )
    assert bounded_gate.current_deck_epoch == 2
    steps_receipt = kernel_receipt(SAMPLE_PROTOCOL_STEPS)
    for i in range(10):
        e_i = bounded_gate.mint(SAMPLE_PROTOCOL_STEPS, nonce=f"bnonce-{i}", lean_kernel_receipt=steps_receipt)
        assert bounded_gate.verify(e_i, actual_protocol=SAMPLE_PROTOCOL_STEPS).passed is True
    assert len(bounded_gate.consumed_nonces) == 5
    persisted = json.loads(state_file.read_text(encoding="utf-8"))
    assert len(persisted["consumed_nonces"]) == 5








