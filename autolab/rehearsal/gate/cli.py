"""Command-line interface for `lab-verify` (`--db`, `--sql`, `--candidates`, `--lean`, `--protocol`, `--json`)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import sys
from typing import Sequence

from .lean_gate import verify_lean
from .mcp_gate import (
    LeanKernelReceipt,
    LeanMcpEnvelope,
    LeanMcpGate,
    issue_lean_kernel_receipt,
    mint_mcp_envelope,
    verify_mcp_envelope,
)
from .protocol_gate import verify_protocol


def _resolve_state_path(explicit: Path | None) -> Path | None:
    if explicit is not None:
        return explicit
    env_state = os.environ.get("LEAN_MCP_STATE_FILE", "").strip()
    if env_state:
        return Path(env_state)
    return None


def _resolve_secret(explicit: str | None, env_var: str) -> str | None:
    """Resolve an explicit secret from CLI or environment, treating empty strings as unset."""
    if explicit is not None:
        return explicit if explicit.strip() else None
    env_val = os.environ.get(env_var, "")
    return env_val if env_val.strip() else None


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="autolab gate",
        description=(
            "Default-deny verification gate for Lean 4 proofs, lab protocols "
            "and Lean-MCP capability envelopes."
        ),
    )
    parser.add_argument("--lean", type=Path, default=None, help="Lean 4 source file to compile and audit.")
    parser.add_argument(
        "--lean-project",
        type=Path,
        default=None,
        help="Optional Lake project directory for compiling --lean imports.",
    )
    parser.add_argument(
        "--lean-static-only",
        action="store_true",
        help="Run only the static Lean scan; never reports PASS because the Lean kernel is not invoked.",
    )
    parser.add_argument(
        "--leanchecker",
        action="store_true",
        help="Replay compiled .olean output through leanchecker when --lean succeeds.",
    )
    parser.add_argument("--protocol", type=Path, default=None, help="Benchtop protocol JSON file to verify.")
    parser.add_argument(
        "--mcp-mint",
        type=str,
        default=None,
        help="Protocol file or 64-hex SHA-256 to mint into a lean-mcp/v1 envelope.",
    )
    parser.add_argument(
        "--mcp-verify",
        type=Path,
        default=None,
        help="Path to a lean-mcp/v1 envelope JSON file to verify.",
    )
    parser.add_argument(
        "--mcp-epoch",
        type=int,
        default=None,
        help="Deck epoch for Lean-MCP envelope minting or verification (default: 1 or state epoch).",
    )
    parser.add_argument(
        "--mcp-secret-key",
        type=str,
        default=None,
        help="Shared HMAC secret key for Lean-MCP envelopes (or set LEAN_MCP_SECRET_KEY).",
    )
    parser.add_argument(
        "--mcp-supervisor-secret-key",
        type=str,
        default=None,
        help="Distinct HMAC secret key for human supervisor co-signatures (or LEAN_MCP_SUPERVISOR_SECRET_KEY).",
    )
    parser.add_argument(
        "--mcp-protocol",
        type=Path,
        default=None,
        help="Actual protocol script/IR file to bind against during --mcp-verify.",
    )
    parser.add_argument(
        "--no-payload-binding",
        action="store_true",
        help="Deprecated: payload binding is mandatory, so verification without --protocol always fails.",
    )
    parser.add_argument(
        "--allow-insecure-dev-key",
        action="store_true",
        help="Explicitly opt into DEFAULT_MCP_SECRET_KEY for local development/testing only.",
    )
    parser.add_argument(
        "--check-lean-kernel",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="Cross-check MCP invariants against the compiled Lean binary (default on; fails closed if missing).",
    )
    parser.add_argument(
        "--mcp-rehearsal",
        type=Path,
        default=None,
        help=(
            "Rehearsal JSON ({pip_min, pip_max, wells, steps}) to run in the compiled Lean kernel at "
            "--mcp-mint; without an accepted rehearsal the envelope has lean_proof_valid=false."
        ),
    )
    parser.add_argument(
        "--lean-kernel-bin",
        type=Path,
        default=None,
        help="Explicit path to compiled lab-verify-lean / autolab-lean binary.",
    )
    parser.add_argument(
        "--mcp-output",
        type=Path,
        default=None,
        help="Optional output JSON path for --mcp-mint.",
    )
    parser.add_argument(
        "--state",
        "--state-file",
        "--mcp-state",
        dest="mcp_state",
        type=Path,
        default=None,
        help="Persistent JSON state file for atomic epoch, nonce, and deferral tracking.",
    )
    parser.add_argument(
        "--mutates-deck-state",
        action="store_true",
        help="Advance persistent current_deck_epoch by 1 when verification passes.",
    )
    parser.add_argument(
        "--stateless-dry-run",
        action="store_true",
        help="Inspect envelope without recording nonce consumption or mutating state.",
    )
    parser.add_argument(
        "--json",
        action="store_true",
        help="Emit untruncated machine-readable JSON verdict output.",
    )
    return parser


def _issue_cli_receipt(mint_target: str, rehearsal_path: Path | None) -> LeanKernelReceipt | None:
    """Run the `--mcp-rehearsal` spec through the compiled Lean kernel, bound to the minted protocol."""
    if rehearsal_path is None:
        return None
    spec = json.loads(rehearsal_path.read_text(encoding="utf-8"))
    if not isinstance(spec, dict):
        raise ValueError("--mcp-rehearsal JSON root must be an object")
    target = mint_target.strip()
    is_sha = len(target) == 64 and all(c in "0123456789abcdefABCDEF" for c in target)
    return issue_lean_kernel_receipt(
        None if is_sha else mint_target,
        protocol_sha256=target if is_sha else None,
        pip_min=spec["pip_min"],
        pip_max=spec["pip_max"],
        wells=spec["wells"],
        steps=[tuple(st) for st in spec["steps"]],
        failed_hashes=spec.get("failed_hashes", ()),
    )


def main(argv: Sequence[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(list(sys.argv[1:] if argv is None else argv))
    state_path = _resolve_state_path(args.mcp_state)

    if args.mcp_mint is not None:
        secret = _resolve_secret(args.mcp_secret_key, "LEAN_MCP_SECRET_KEY")
        sup_secret = _resolve_secret(args.mcp_supervisor_secret_key, "LEAN_MCP_SUPERVISOR_SECRET_KEY")
        allow_dev = bool(args.allow_insecure_dev_key)
        try:
            receipt = _issue_cli_receipt(args.mcp_mint, args.mcp_rehearsal)
            if state_path is not None:
                gate = LeanMcpGate(
                    secret_key=secret,
                    supervisor_secret_key=sup_secret,
                    initial_deck_epoch=1 if args.mcp_epoch is None else args.mcp_epoch,
                    check_lean_kernel=False,
                    state_path=state_path,
                    allow_insecure_dev_key=allow_dev,
                )
                env = gate.mint(args.mcp_mint, token_epoch=args.mcp_epoch, lean_kernel_receipt=receipt)
            else:
                env = mint_mcp_envelope(
                    args.mcp_mint,
                    secret_key=secret,
                    supervisor_secret_key=sup_secret,
                    token_epoch=1 if args.mcp_epoch is None else args.mcp_epoch,
                    allow_insecure_dev_key=allow_dev,
                    lean_kernel_receipt=receipt,
                )
        except (OSError, PermissionError, TypeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        rendered = env.to_json(indent=2)
        if args.mcp_output is not None:
            args.mcp_output.parent.mkdir(parents=True, exist_ok=True)
            args.mcp_output.write_text(rendered + "\n", encoding="utf-8", newline="\n")
        else:
            print(rendered)
        return 0

    if args.mcp_verify is not None:
        secret = _resolve_secret(args.mcp_secret_key, "LEAN_MCP_SECRET_KEY")
        sup_secret = _resolve_secret(args.mcp_supervisor_secret_key, "LEAN_MCP_SUPERVISOR_SECRET_KEY")
        allow_dev = bool(args.allow_insecure_dev_key)
        require_binding = not bool(args.no_payload_binding)
        try:
            if state_path is not None:
                gate = LeanMcpGate(
                    secret_key=secret,
                    supervisor_secret_key=sup_secret,
                    initial_deck_epoch=1 if args.mcp_epoch is None else args.mcp_epoch,
                    check_lean_kernel=args.check_lean_kernel,
                    lean_kernel_bin=args.lean_kernel_bin,
                    state_path=state_path,
                    allow_insecure_dev_key=allow_dev,
                )
                verdict = gate.verify(
                    args.mcp_verify,
                    actual_protocol=args.mcp_protocol,
                    require_payload_binding=require_binding,
                    supervisor_secret_key=sup_secret,
                    mutates_deck_state=args.mutates_deck_state,
                    stateless_dry_run=args.stateless_dry_run,
                )
            else:
                verdict = verify_mcp_envelope(
                    args.mcp_verify,
                    secret_key=secret,
                    supervisor_secret_key=sup_secret,
                    current_deck_epoch=1 if args.mcp_epoch is None else args.mcp_epoch,
                    actual_protocol=args.mcp_protocol,
                    require_payload_binding=require_binding,
                    check_lean_kernel=args.check_lean_kernel,
                    lean_kernel_bin=args.lean_kernel_bin,
                    allow_insecure_dev_key=allow_dev,
                )
        except (OSError, PermissionError, TimeoutError, TypeError, ValueError) as exc:
            print(f"ERROR: {exc}", file=sys.stderr)
            return 1
        if args.json:
            payload = verdict.to_dict()
            try:
                parsed_env = LeanMcpEnvelope.from_json(args.mcp_verify)
                payload["static_check_passed"] = bool(parsed_env.static_check_passed and verdict.passed)
            except (OSError, ValueError, json.JSONDecodeError):
                payload["static_check_passed"] = False
            print(json.dumps(payload, indent=2))
        else:
            status = "PASS" if verdict.passed else f"FAIL ({verdict.layer})"
            print(f"{status}: {verdict.reason}")
        return 0 if verdict.passed else 1

    if args.lean is not None:
        verdict = verify_lean(
            args.lean,
            project_dir=args.lean_project,
            static_only=args.lean_static_only,
            run_leanchecker=args.leanchecker,
        )
        if args.json:
            print(json.dumps(verdict.to_dict(), indent=2))
        else:
            print(f"{'PASS' if verdict.passed else 'FAIL'}: {verdict.reason}")
        return 0 if verdict.passed else 1

    if args.protocol is not None:
        verdict = verify_protocol(args.protocol)
        if args.json:
            print(json.dumps(verdict.to_dict(), indent=2))
        else:
            print(f"{'PASS' if verdict.passed else 'FAIL'}: {verdict.reason}")
        return 0 if verdict.passed else 1

    parser.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
