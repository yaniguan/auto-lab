# Cross-Experiment Memory with Privacy Partitioning

Package: `autolab/cross_memory/` · Tests: `tests/cross_memory/`

## The driving question

One machine runs experiment A, then experiment B. Should A's results or process influence B?

- **Within one campaign:** yes, fully. Working state, transcripts, and lessons flow freely.
- **Across campaigns, projects, or tenants:** only through governance. Raw and intermediate
  memory stays in its partition. The only things that cross are (a) instrument physical state
  (Tier M), which must cross for safety, and (b) validated, anonymized, mechanistic invariants
  (Tier 3) that passed the promotion gate.

Partitioning addresses two separate failure modes. **Confidentiality:** B must not read or
reconstruct A's chemical matter, readouts, or program direction. **Epistemic hygiene:** a
correlation from a single partition may be an artifact of that partition's reagent lots or
plate supplier. Cross-partition replication (gate clause G8) is the falsifier for that class
of error.

## Architecture

```mermaid
flowchart TB
    subgraph P_A["Partition A = (tenant, project, campaign)"]
        A0["Tier 0 Working<br/>exact partition match"]
        A1["Tier 1 Episodic<br/>raw traces, identities<br/>encrypted at rest"]
        A2["Tier 2 Reflection<br/>staged candidates,<br/>gate evaluations"]
    end
    subgraph P_B["Partition B"]
        B0["Tier 0"]
        B1["Tier 1"]
        B2["Tier 2"]
    end
    HA(["PartitionHandle A"]) --> A0 & A1 & A2
    HB(["PartitionHandle B"]) --> B0 & B1 & B2
    A2 -- "scrub + PromotionGate G1..G11" --> R{{"single-use<br/>store-MACed receipt"}}
    R --> T3["Tier 3 Semantic<br/>global, read-only invariants"]
    T3 --> HA & HB
    TM["Tier M Machine state<br/>strict schema, no semantics"] <--> HA & HB
    HB -. "denied by default, audited" .-x A1
    AUD[("hash-chained audit log")]
```

## Modules and types

| Module | Main types | Role |
| :--- | :--- | :--- |
| `partition.py` | `PartitionKey`, `PartitionKeyError`, `GLOBAL_SEMANTIC_PARTITION`, `GLOBAL_MACHINE_PARTITION` | Frozen, validated `(tenant_id, project_id, campaign_id)` with canonical JSON and digest |
| `tiers.py` | `Tier`, `CausalValidity`, `PromotionState`, `Sensitivity`, `ACCESS_POLICY` | Tier model and tags |
| `records.py` | `MemoryRecord`, `PartitionChain` | Records whose id and chain hash commit to the partition key |
| `store.py` | `PartitionedMemoryStore`, `PartitionHandle`, `Role`, `GateReceipt` | Storage, capability handles, access control, Tier 3 write path |
| `gate.py` | `PromotionGate`, `GateConfig`, `PromotionEvidence` (+ per-clause evidence types), `SignerRegistry`, `GateEvaluation`, `PromotionOutcome` | Fail-closed promotion gate |
| `scrub.py` | `scrub_candidate`, `ScrubResult`, `scan_residual_identifiers`, `validate_invariant_shape` | Identity erasure, class abstraction, coarsening, residual scan |
| `machine_state.py` | `MachineStateStore`, `validate_machine_state` | Tier M |
| `audit.py` | `AuditLog`, `AuditEvent` | Hash-chained access log |
| `crypto.py` | `PayloadCipher`, `derive_key` | Per-(tenant, project) encryption at rest, standard library only |

This package is new and does not change `autolab/memory.py` or `autolab/decision/memory.py`.

## Partition scheme

- `PartitionKey(tenant_id, project_id, campaign_id)`. Identifiers are opaque:
  `[a-z0-9][a-z0-9_-]{0,63}`. That rules out path separators, whitespace, and uppercase names.
  Identifiers of the form `__x__` are reserved for the store's global partitions, and handles
  cannot be issued for them.
- The primary key of every record is `(partition, tier, record_id)`.
- `record_id = sha256(canonical(body))`, where the body includes the partition, tier, kind,
  sequence number, payload, sensitivity, causal validity, and promotion state.
- Each partition has an append-only chain. Its genesis hash is
  `sha256("…|genesis|" + canonical(partition))`, and each entry hash links `prev_hash`,
  `record_id`, and the canonical partition.
- File layout: `root/partitions/<tenant>/<project>/<campaign>.jsonl` (one directory per
  `(tenant, project)`), `root/global/semantic.jsonl`, `root/global/machine.jsonl`, and
  `root/audit.jsonl`. With a `master_key`, every Tier 0-2 payload is encrypted under a key
  derived per `(tenant_id, project_id)`. The associated data binds partition, tier, kind,
  sequence number, and record id.

## Tiers and access rules

| Tier | Contents | Read rule for a handle bound to `p` | Write |
| :--- | :--- | :--- | :--- |
| 0 Working | intra-campaign state | target == `p` | own partition |
| 1 Episodic | raw trajectories, telemetry, spectra, operator logs, reagent identities, identity registry | target == `p`; a sibling campaign in the same `(tenant, project)` needs an explicit `grant_episodic` | own partition |
| 2 Reflection | staged candidates, gate evaluations | target == `p`; the same tenant with the `STAGING_REVIEWER` role | own partition (gate-written kinds are refused) |
| 3 Semantic | anonymized mechanistic invariants | global | only `commit_semantic` with a gate receipt |
| M Machine | deck epoch, tips, contamination, thermal history, calibration dates, wear | global | global, strict schema |

Every other access is denied. The store denies on: an unknown record id (reported with the same
message as a forbidden one, so the store cannot be used to test whether a record exists), a
forged, revoked, or foreign handle, a malformed or reserved target, an exception raised during
the check, or a failure to append to the audit log. Every decision is audited with the
requesting partition, requester, action, tier, target partition, record id, outcome, and
reason. Audit entries never include payloads. Returned records are detached copies.
`PartitionHandle` and `PartitionedMemoryStore` refuse pickling and deep copying.

## Promotion gate

The design page defines ten clauses, G1-G10. This implementation enforces all ten, with
k >= 5 inside G9, and additionally requires **G11 dual sign-off for every promotion**, because
every Tier 3 record can be read by every tenant. The gate is a fail-closed conjunction:

- Missing evidence fails the clause.
- An exception while evaluating a clause fails that clause.
- All clauses are evaluated, so the evaluation is a complete audit artifact.

| Clause | Pass condition (default threshold) |
| :--- | :--- |
| G1 Causal attribution | effective outcome `CERTIFIED_POSITIVE`/`CERTIFIED_NEGATIVE`; `EXECUTION_ARTIFACT` → REJECT; an unresolved `AMBIGUOUS_CHARACTERIZATION` fails |
| G2 Orthogonal resolution | if G1 was ambiguous: at least 1 independent modality (distinct from the primary) and a certified resolved outcome |
| G3 Execution hygiene | dispense error ≤ 50‰, positive-control recovery ≥ 800‰, Z′ ≥ 500‰ (that is, ≥ 0.5) |
| G4 Mechanistic content | non-empty first-principle law and causal chain |
| G5 Within-partition replication | ≥ 3 distinct runs, ≥ 2 deck epochs, ≥ 2 operators |
| G6 Statistical strength | split-conformal interval at α ≤ 100‰ excludes the null (preferred). An undersized calibration set, where `ceil((n+1)(1-α)) > n`, abstains. Otherwise BF10 ≥ 10 with ≥ 3 observations |
| G7 Confounder nulls | effect Sliced-W2 ≥ inert null + margin and ≥ permutation null + margin (margin 0.05). A failure tags the candidate `CONFOUNDED_UNRESOLVED` |
| G8 Cross-partition replication | G1-G7 passed in gate evaluations from ≥ 2 distinct **tenants** (counted by the store), **or** a stated law that the simulator reproduced with residual ≤ its calibrated band |
| G9 Scrub + k-anonymity | zero residual identifiers and zero schema errors; numeric values coarsened to bins; every disclosed reagent class has ≥ 5 distinct members across ≥ 2 partitions (counted by the store); re-identification probe negative (a probe exception counts as re-identified); DP ε budget available |
| G10 Causal graph | acyclic; cause and effect present; cause strictly upstream of effect. A reversed or cyclic graph → REJECT |
| G11 Dual sign-off | valid signatures from a registered domain scientist and a distinct registered governance owner over `signoff_message(record_hash)`; HMAC-SHA256 or Ed25519 |

**Verdicts.** `PROMOTE` requires every clause to pass and a promotable causal validity tag.
`REJECT` means a failure shows the candidate itself is invalid (G1 execution artifact, G3, or
G10). Everything else is `HOLD_IN_TIER2`. An evaluation records `first_violated_clause`, every
clause result, the scrubbed invariant, and a `gate_hash` (SHA-256 over the canonical
evaluation). It is stored as a Tier 2 record in the source partition.

**Causal validity tags.** `MECHANISTIC_DERIVED` when G8 passed through the simulator
derivation. `MECHANISTIC_REPLICATED` when G8 passed through cross-tenant replication.
`EMPIRICAL_CORRELATION` is defined for schema completeness, but G4 is hard, so this gate never
promotes it. `CONFOUNDED_UNRESOLVED` is never promoted, and the store refuses it even when a
receipt is presented.

**Design floors.** `GateConfig` raises if any threshold is configured below the values above
(for example `k_anonymity=4` or `min_replications=2`).

**Cross-partition facts are not caller-supplied.** The counts of replicating tenants and of
members per class are computed inside the store from its own hash-verified records, so a
caller cannot assert them. Only counts reach the gate.

**Tier 3 write path.** After a `PROMOTE` verdict, the store mints a `GateReceipt` with an HMAC
under a secret that is never exposed and is generated per store instance. The receipt is bound
to the candidate id, the invariant hash, the gate hash, and the tag, and it is single-use.
`commit_semantic` also re-validates the invariant shape and re-scans for residual identifiers
(defense in depth). Forged, foreign, replayed, or mismatched receipts raise `ReceiptError`.

## Scrubbing (G9)

1. **Identity erasure by allowlist.** Only the invariant fields (`concept_id`, `statement`,
   `governing_law`, `causal_mechanism`, `parameter_scaling`, `validity_envelope`,
   `reagent_classes`, `labware_classes`, `mechanism_tags`) are produced. Sample ids, SMILES,
   InChI/InChIKey, CAS numbers, lots, internal codes, operator ids, paths, serials, timestamps,
   and raw events are dropped. Their values are also collected for the residual scan.
2. **Class abstraction.** Reagent identities in free text are replaced by their
   controlled-vocabulary reagent class. A class term that embeds the identity is rejected.
3. **Coarsening.** Temperature is binned to 10 °C, pH to 1 unit, vapor pressure to 1 kPa,
   duration to 4 h, and viscosity and volume to decades. Parameter scalings are rounded to 2
   significant figures.
4. **Residual scan.** Regexes detect InChI, InChIKey, CAS numbers, UUIDs, paths and data file
   names, lots, serials, sample and operator ids, internal codes, sub-day timestamps, e-mail
   addresses, and over-precise measured values. A SMILES heuristic flags tokens, and the
   identity strings registered by the source partition (`register_identities`, stored in
   Tier 1) are matched both as tokens and after normalization.
5. **Re-identification probe hook.** `PromotionGate(reidentification_probe=...)` has the
   signature `(invariant, source_identities) -> bool`. The default checks registered identities.
6. **DP budget.** A per-`(tenant, project)` ε ledger. Each promotion spends
   `dp_epsilon_per_promotion`; when the budget is exhausted, G9 fails.

Tier 3 payloads are exactly `{invariant, causal_validity, gate_hash, evidence_summary}`. The
evidence summary holds coarse counts only.

## Evidence provenance

A promotion request carries only the candidate id and the sign-off signatures. Evidence comes
from Tier 2 records of kind promotion_evidence in the candidate's own partition, written only
through an EvidenceRecorder issued by the store to the data-acquisition side. Partition
handles cannot write that kind, and a recorder is bound to one partition and accepts only that
partition's staged candidates. The latest verified evidence record for the candidate is used;
a candidate with no recorded evidence is denied.

From the recorded inputs the store recomputes:

- G1, G2, G3: attribute_assay_outcome and effective_attribution from each run's
  AssayTelemetry and optional OrthogonalAssayReadout. The weakest run decides.
- G5: distinct run ids, deck epochs, and operators from the recorded runs.
- G7: exact 1-D Wasserstein-2 distances between the recorded effect, inert-null, and
  permutation-null samples and the baseline samples.
- G8 derivation: residual = |predicted - simulated|, reproduced when residual <= calibrated
  residual band. A claimed reproduced flag is ignored.

Malformed evidence is refused at recording time.

## Durability

A store opened with a root directory persists:

- one hash-chained JSONL file per partition, the Tier 3 chain, the Tier M chain, and the audit
  chain, each append fsync-ed;
- control/journal.jsonl, a hash-chained, fsync-ed journal of partition registrations, Tier 1
  grants and revocations, and differential-privacy spend per (tenant, project).

On open the store replays the journal, so grants, revocations, the privacy budget, and the
partition registry survive a process restart. It refuses to open if the journal is edited,
reordered, has entries deleted or an unknown type, ends in a torn line, or if a partition
chain exists without a registration. An exclusive file lock allows one process per root.

## Tier M

`MachineStateStore` accepts only these fields: `deck_epoch`, `tip_inventory` (slot → count),
`contamination_flags` (location → bool), `thermal_history` (block, 10 °C temperature bin,
cycles), `calibration_dates` (component → `YYYY-MM-DD`), and `wear_counters`. Keys come from
closed enumerations. Unknown fields, string values, reagent names, well contents, objectives,
and notes are rejected, not dropped. Entries are hash chained and do not record which
partition wrote them (the audit log does).

## Isolation guarantees and the tests that prove them

| Guarantee | Tests |
| :--- | :--- |
| T1 same-partition reads of Tier 0/1/2 work; copies are returned | `test_isolation.py::test_t1_*` |
| T2 cross-partition raw reads are denied by default (tenant, project, and campaign cases; get, list, iteration, export, serialization, id guessing; grants and roles; exceptions and audit failures deny; forged, revoked, or mutated handles) | `test_isolation.py::test_t2_*` |
| T3 only gate-passed invariants promote; every single-clause failure G1-G11 blocks; missing evidence denies; direct, forged, replayed, or mismatched receipts are rejected; config floors hold | `test_promotion_gate.py` |
| T4 no identities or raw traces in Tier 3; residual identifiers fail G9; k < 5 or a single partition fails; the probe and DP budget are enforced | `test_scrub_and_identity.py` |
| T5 payload tampering, partition relabeling, moving records between files, ciphertext edits, a wrong key, and Tier 3 or audit tampering are all detected | `test_integrity.py` |
| T6 Tier M crosses partitions; semantic or free-text writes are rejected; the writer is not recorded | `test_machine_state_and_audit.py::test_t6_*` |
| T7 the audit log records ALLOW and DENY with partition, requester, tier, and outcome | `test_machine_state_and_audit.py::test_t7_*` |
| T8 records, promotions, grants, revocations, the privacy budget, and k-anonymity inputs survive restart, including a separate process; journal tampering and a second process on the same root are refused | `test_durability_and_evidence.py` |
| T9 the requester cannot supply or write evidence; recorders are partition-bound; derivation verdicts are recomputed; malformed evidence is refused | `test_durability_and_evidence.py` |

## Dependencies on open work (PR #52 and PR #53)

The memory layer is independent of PR #52 (Safety Kernel) and PR #53 (Three-Plane
architecture). It imports from neither, and neither is needed to run or test it. Once they
merge, the intended connections are:

- **Proposal Plane (PR #53)** receives one `PartitionHandle` for the campaign it serves. It can
  therefore read only its own Tier 0-2 memory, global Tier 3 invariants, and Tier M. It never
  holds the store or a second handle, so a prompt-injection or confused-deputy error has no
  credential it could misuse for a cross-partition read.
- **Safety Kernel (PR #52)** reads Tier M (deck epoch, contamination, calibration) through a
  handle, so machine-state safety checks keep working across tenants. It can also treat
  `EMPIRICAL_CORRELATION` and `CONFOUNDED_UNRESOLVED` as ineligible to justify novel protocols.
- The Lean theorem M7 (partition soundness of context packing) from the design notes is not
  implemented here. The Python access policy is the reference it would mirror.

## Limitations

- In-process enforcement: Python cannot stop code running in the same process from reaching
  private attributes. Handles are unforgeable against the store's checks, but the trust
  boundary is the process that holds the store. In production, run the store as a separate
  service.
- `crypto.py` is an HMAC-SHA256 counter-mode stream cipher with encrypt-then-MAC. It relies on
  the standard PRF assumption but is not a vetted AEAD; swap in AES-GCM for production.
- Evidence is recorded by an EvidenceRecorder, which is a trusted data-acquisition capability.
  The store recomputes attribution, hygiene, replication, confounder distances, and the
  derivation residual from the recorded inputs, but it trusts that the recorder wrote the
  instrument's real telemetry and samples. Binding recorder writes to signed instrument logs
  is future work. G8 replication counts other tenants' gate evaluations, which rest on their
  recorded evidence.
- Statistics (calibration scores, Bayes factor) and causal-graph edges are recorded inputs
  that the gate checks but does not recompute from raw data.
- Deleting the tail of the control journal, or deleting a whole partition file together with
  its registration, is not detectable from the files alone. Detecting truncation needs an
  external anchor, such as the sealed head commitment used by the certified ledger.
- A store without a root directory is in-memory only and is meant for tests.
- k-anonymity counts distinct normalized identity strings. Two names for the same compound
  count twice, and canonical structure keys (RDKit) would be stricter.
- The SMILES heuristic misses short bare strings such as `CCO`. Registered identities are the
  primary defense for those.
- The DP component is budget accounting only. Numeric outputs are coarsened, not
  noise-perturbed.
- Expiry, contradiction detection, and retraction propagation of Tier 3 records are not
  implemented. `PromotionState` defines the states.
- The receipt secret lives in memory per store instance. Receipts do not survive a restart
  (promotion commits immediately, so none are outstanding).
