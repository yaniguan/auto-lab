# First-principles generalization

This document describes the first-principles generalization layer in `autolab/generalization/`.
The layer helps the reasoning side propose protocols that go beyond copied training examples,
while a minimal floor of ordering and physical logic stays fail-closed. The reasoning side
only proposes. It has no actuation authority.

```mermaid
flowchart LR
  S[3D structure] --> A[ATOM-style 3D-RoPE adapter]
  A --> R[Reasoning proposal]
  P[Multi-scale physics proxies] --> R
  R --> F{Hard-constraint floor F1-F6}
  F -- denied --> X[Rejected with named rules]
  F -- passes F1-F5 --> U[Screening funnel]
  U --> S4[Stage 4 safety authorization]
  S4 --> W[1-10 physical probes]
  RW[Mechanistic reward] --> R
```

## 1. ATOM-style 3D-RoPE perception adapter

`perception_adapter.py` turns a molecule into one token per atom. Each atom carries invariant
scalars: atomic number, formal charge, hybridization, Gasteiger partial charge, aromaticity,
hydrogen count, ring membership, and the CIP stereochemical label. The 3D position is the
geometric payload. Atom order is the RDKit canonical rank, so tokenization is deterministic.

`Rotary3D` splits the head dimension into x, y, and z blocks and rotates each pair by an angle
proportional to that coordinate. The attention logit between two atoms then depends on the
displacement between them, so it is invariant to translation. The axes are fixed in the
coordinate frame, so these logits are not invariant to rotation. Rotation invariance of the
adapter output comes from the message-passing trunk, which uses distances, bond orders, and
direction vectors.

The trunk has an invariant scalar path and an equivariant vector path. Language-facing
`atom_tokens` contain only parity-even quantities: input scalars, trunk scalars, vector norms,
absolute chirality, and squared chirality. `vector_features` are equivariant. `chirality` is a
signed triple product over bonded neighbours ordered by canonical rank, so it changes sign
under reflection and is equivariant under atom permutation.

The weights are a seeded fixed initialization that defines the interface. They are not trained.

Checked properties (`tests/generalization/test_perception_adapter.py`):

- rotation plus translation: scalar outputs and language tokens invariant, vectors equivariant, relative error below 1e-5
- translation: all outputs invariant
- reflection: chirality changes sign, parity-even tokens unchanged
- enantiomer pairs: CIP labels and language tokens differ; the mirrored geometry reverses the stereocenter pseudoscalar
- atom permutation: outputs permute with the atoms
- canonical-order ablation: canonical reordering reproduces the same per-atom outputs
- 3D-RoPE logits: unchanged by translation and equal to the explicit relative-displacement form
- axis-aligned RoPE logits do change under rotation, and the test records that fact
- malformed SMILES, invalid permutations, and non-finite coordinates are rejected

Limit: language non-regression cannot be measured here, because no trained language-model
interface is attached. The adapter does not modify or retrain any language model.

## 2. Multi-scale physics stack hooks

`physics_hooks.py` defines `PhysicsRegistry`, `ValidityEnvelope`, and `ProxySignal`.
Scales are electronic, atomistic, mesoscale, device, continuum, and latent. A signal carries
value, optional uncertainty, provenance, status, and an in-envelope flag.

Concrete proxies call existing simulator code:

- `continuum.antoine_water_psat` calls `antoine_psat_pa`, valid for 1 to 100 C
- `continuum.well_evaporation_rate` calls `compute_evaporation_rate_ul_s`
- `continuum.arrhenius_enzyme_rate` calls `arrhenius_enzyme_rate`
- `continuum.protocol_multiphysics` calls `simulate_protocol_multiphysics` on a catalog protocol

A query outside the envelope is returned as `out_of_envelope` with no value, and
`PhysicsRegistry.evaluate` short-circuits before invoking the proxy so expensive simulations
are not run on out-of-envelope inputs. An unregistered proxy returns `unavailable` with no
value. An exception or invalid uncertainty returns `error`.

`DurablePhysicsCache` stores expensive offline results, such as DFT values, in SQLite keyed by
canonical isomeric SMILES and method. Reads never start a computation. Each record has a
SHA-256 digest over schema, key, method, payload, envelope, and provenance. A mismatch is an
integrity error and no value is returned. Cache hits enforce the stored per-record
`ValidityEnvelope` against query parameters and return `out_of_envelope` when out of bounds.
`CachedElectronicProxy` exposes the cache as an electronic-scale proxy.

Not wired yet: atomistic PFF/MD, mesoscale kMC, device P2D, and latent dynamics have registry
slots by scale, but no concrete proxy is registered for them in this change.

## 3. Hard-constraint floor

`hard_constraint_floor.py` evaluates six rules. The verdict lists every rule. Any violation,
malformed input, unknown operation, or checker exception denies the proposal.

| Rule | Meaning | Denial examples covered by tests |
| --- | --- | --- |
| F1 | Causal ordering: declared edges and well data hazards form a DAG respected by the ranked schedule; a step may not act on an empty well that only a later step fills | reversed dependency, cycle, rank inversion |
| F2 | Conservation: volume and solute balance exactly after every step, using exact rational affine forms so uncertain inputs stay correlated; evaporation and solvent addition are accounted; a novel manual step must declare its effect | transfer larger than the source, undeclared manual effect, evaporation that empties a well |
| F3 | Resource continuity: tip pick/drop pairing, no pipette access to a sealed well, frozen wells, centrifuge/reflux require a seal, capacity and dead volume across crisp and non-crisp transfers, make-up volumes, incubation evaporation, and declared manual effects | drop without pick, double pick, held tip at the end, transfer without tip, sealed access, crisp and interval overflow, dead-volume underflow, manual overflow |
| F4 | Instrument envelope: well-formedness (`.wf`) of every `FuzzyVal` field across all ops, mix shear against the cargo cap (3000, 900, 600, 350 s^-1), minimum strokes, positive transfer volume, temperature within -90 C to 100 C | shear one unit above each cargo cap, inverted fuzzy intervals, out-of-range temperatures |
| F5 | Modal firewall: blocking holes halt; endpoint holes need a sensor obligation discharged by a matching sensor observation on the same well at or after the step in scheduled order | blocking hole, unobserved endpoint, missing sensor, wrong sensor obligation, observation before endpoint |
| F6 | Safety authorization: `hardware_spec` and `hardware_wells` must bind structurally to `ir`, and the pre-hardware safety decoder must return `AUTHORIZED_FOR_HARDWARE` with `authorized=True`, no Try-Again repair, and unmodified verified commands | missing hardware specification, unbound hardware spec, Try-Again-repaired unsafe spec, decoder denial, decoder exception |

A novel protocol with independent steps in an unusual order and non-standard volumes passes
all six rules when its hardware specification is authorized. Novel `OpManualTacit` steps are
allowed when they declare their effect on volume and solute and are not blocking.

Limit: F6 uses the pre-hardware decoder on main. It does not import the Safety Kernel from
PR #52, which is not merged. Tip state is enforced only when the protocol contains pick or
drop operations, because the ProtoIR v1 interpreter does not otherwise model the tip.

## 4. Reward shift

`reward.py` implements:

- `R_mech`: dimensional consistency, magnitude entailed by the stated law (proportional, inverse, linear difference), direction, Arrhenius direction below denaturation, and agreement with a solver value
- `R_pred`: Winkler interval score mapped to (0, 1], and exact ensemble CRPS
- `R_falsify`: zero unless a discriminating observable and distinct predictions for the hypothesis and its negation are stated; then credit for a vehicle blank and each required isolating control
- `R_repair`: 1 only when the seeded fault is named and the objective returns within tolerance; partial recovery gets partial credit
- `R_tool`: fraction of quantitative claims backed by a certified solver whose value matches within tolerance and dimension
- `R_abstain`: in [-1, 1]; abstaining under weak or contested evidence scores above a confident wrong answer
- `P_floor`: 1 when any floor rule fails

`lambda_floor = sum of weights + abstain weight + 1`. Tests check that the best possible
floor-violating score is below the worst floor-respecting score by at least the margin.
`rank_preference_pairs` ranks by the composite reward.

## 5. DiscriminatingAdvisor and screening funnel

`screening.py` scores a design by the weighted Jensen-Shannon divergence among the predictive
distributions of competing mechanistic hypotheses. Designs outside the trust region are not
scored and are listed as frontier stepping stones. The selected design comes with a vehicle
blank, a matched reference, and a perturbation control. `update` applies a Bayesian update
from an attributed outcome bin.

The funnel has four stages: floor; cheap proxy, conformal band, and information gain;
multiphysics Monte Carlo and critic; safety authorization and review. Each stage records
counts and rejection reasons. A stage error rejects the candidate.

`wired_funnel.py` connects stage 1 to floor rules F1-F5, stage 2 to the Arrhenius proxy
(rejecting out-of-envelope/error results rather than routing them to the conformal frontier)
and the advisor, stage 3 to `continuum.protocol_multiphysics` simulating the candidate's own
compiled `proposal.ir` (rejecting mismatched `protocol_id`), and stage 4 to the full floor,
including F6.

Measured in tests on this branch:

- synthetic stage functions, 20,000 candidates: 20000 -> 13832 -> 1500 -> 150 -> 10 in 0.033 s
- wired funnel, 200 candidates: 200 -> 180 -> 40 -> 20 -> 10 in 0.79 s

Limit: the large 20,000-candidate run uses synthetic stage predicates to measure reduction,
rejection, and fail-closed behavior. The wired run uses the real components on 200 candidates.
High-dimensional sliced Wasserstein scoring is not included; the advisor scores discrete
readout distributions.

## Dependencies

This branch starts from main and does not import PR #52, #53, or #54.

- PR #52 (Safety Kernel): F6 and funnel stage 4 should call that kernel once it is merged. Until then they call the pre-hardware decoder on main and deny when authorization is absent.
- PR #53 (Three-Plane architecture): the adapter, proxies, advisor, and reward belong on the reasoning plane, and the floor belongs on the governance plane. The plane boundaries should be applied after that PR lands.
- PR #54 (cross-experiment memory): cached physics results and attributed outcomes used by the advisor posterior are candidates for the durable memory tier. This branch keeps its own SQLite physics cache and does not import that memory layer.
