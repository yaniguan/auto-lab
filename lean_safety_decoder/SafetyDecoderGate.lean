/-!
# PreHardwareSafety: End-to-End Formal Safety Gate for Pre-Hardware Robotic Decoding

Formalizes Auto-Lab's 3-stage pre-hardware safety decoder in Lean 4.36.0:

1. **Stage 1 (`ConformalStratum` & `escalateConformalSet`)**:
   4-stratum epistemic taxonomy (`stratum0Deductive`, `stratum1TacitPrecondition`,
   `stratum2QuarantinedMegatheorem`, `stratum3EmpiricalWetLabOracle`) and fail-closed
   worst-case escalation across a non-empty split-conformal prediction set `C_alpha`.
   Proves `quarantined_in_conformal_set_always_blocks`.

2. **Stage 2 (`PreconditionAttempt`, `runTryAgainAt5`, & Anti-Cheat Gate)**:
   Bounded `K <= 5` `Qwen3-8B` precondition-discovery rollback with tabu duplicate
   filtering and anti-cheat rejection of vacuous (`False -> ...`) or `: Bool` wrapper
   smuggling (`hasVacuousOrBoolSmuggling = true`).
   Proves `cheating_or_exhausted_try_again_never_dispatches`.

3. **Stage 3 (`ExactRationalWell`, `exactHalTransfer`, `runExactHalSchedule`, & `authorizeHardwareDispatch`)**:
   Totalization-free nanoliter (`volNl`) and femtomole (`scaledSoluteFmol`) deck twin
   with static/checked guards (`0 < src.volNl`, `src.deadVolNl + vNl <= src.volNl`,
   `dst.volNl + vNl <= dst.capNl`, `!src.frozen && !dst.frozen`, `!src.sealed && !dst.sealed`,
   and high-temperature seal `tempC < 80 ∨ w.sealed = true`), plus quantitative
   `EmpiricalReadoutCertificate` gating (`replicateCount >= 2`, positive/negative controls)
   on `stratum3EmpiricalWetLabOracle` steps.
   Proves:
   - `exact_hal_transfer_conserves_volume_and_solute`
   - `run_exact_hal_schedule_conserves_deck_volume_and_solute`
   - `legacy_dilute_10step_dropout_blocked_and_repaired`
   - `empirical_stratum3_requires_wetlab_readout_before_continuation`
   - `hardware_dispatch_end_to_end_soundness`
   - `nonvacuous_prehardware_dispatch_witness`

4. **Evaporation and tip film (Phase 1, P5/P6)**: `incubate` records a sound worst-case
   evaporation bound (`evapBoundNl`, zero when sealed) in `evapLossNl`; aspiration and mix are
   checked against the lower bound `volNl - evapLossNl`, capacity against the upper bound
   `volNl`. Proves `evapBoundNl_sound`,
   `run_exact_hal_schedule_volume_nonincreasing_with_evaporation`,
   `incubate_respects_dead_volume_floor`, and, for an explicit tip-film model,
   `runFilm_residual_bounded` and `dispense_delivery_within_film_tolerance`.

5. **Phase 1 obligations P1, P7, P8, P9** (end of file):
   - P1 `kernelFilter`: contraction, order-preserving sub-list, monotonicity, idempotence,
     and shrinking under added constraints (`kernelFilter_tighten`).
   - P7 `hmacAuthentic` and the live kernel receipt are external assumptions, discharged in
     Python; `unauthenticated_readout_never_closes_loop`.
   - P8 `dispatchWithBinding`: `verified_envelope_dispatch_sound` (collision resistance is an
     explicit hypothesis) and `binding_mismatch_never_dispatches`.
   - P9 conformal coverage is the explicit hypothesis `ConformalCoverage`; the empty-set
     fallback needs none: `empty_conformal_set_fallback_forces_safeHold`.
-/

namespace PreHardwareSafety

/-! ## Stage 1: Split-Conformal 4-Stratum Obstruction Routing & Fail-Closed Escalation -/

inductive ConformalStratum where
  | stratum0Deductive
  | stratum1TacitPrecondition
  | stratum2QuarantinedMegatheorem
  | stratum3EmpiricalWetLabOracle
  deriving DecidableEq, Repr

/-- Monotone fail-closed risk ordering:
    `stratum0Deductive (0) < stratum1TacitPrecondition (1) < stratum3EmpiricalWetLabOracle (2) < stratum2QuarantinedMegatheorem (3)`. -/
def stratumRiskRank : ConformalStratum → Nat
  | .stratum0Deductive              => 0
  | .stratum1TacitPrecondition      => 1
  | .stratum3EmpiricalWetLabOracle  => 2
  | .stratum2QuarantinedMegatheorem => 3

def maxRiskStratum (a b : ConformalStratum) : ConformalStratum :=
  if stratumRiskRank b ≤ stratumRiskRank a then a else b

/-- Fail-closed worst-case escalation over a split-conformal prediction set `C_alpha`.
    Returns `none` on an empty prediction set (which also blocks dispatch fail-closed). -/
def escalateConformalSet : List ConformalStratum → Option ConformalStratum
  | []      => none
  | [s]     => some s
  | s :: rest =>
    match escalateConformalSet rest with
    | none   => some s
    | some r => some (maxRiskStratum s r)

theorem stratumRiskRank_le_three (s : ConformalStratum) : stratumRiskRank s ≤ 3 := by
  cases s <;> decide

theorem stratumRiskRank_eq_three_iff (s : ConformalStratum) :
    stratumRiskRank s = 3 ↔ s = .stratum2QuarantinedMegatheorem := by
  cases s <;> decide

theorem maxRiskStratum_rank_left (a b : ConformalStratum) :
    stratumRiskRank a ≤ stratumRiskRank (maxRiskStratum a b) := by
  unfold maxRiskStratum
  split <;> omega

theorem maxRiskStratum_rank_right (a b : ConformalStratum) :
    stratumRiskRank b ≤ stratumRiskRank (maxRiskStratum a b) := by
  unfold maxRiskStratum
  split <;> omega

theorem escalateConformalSet_none_iff :
    ∀ (cset : List ConformalStratum), escalateConformalSet cset = none ↔ cset = []
  | [] => by simp [escalateConformalSet]
  | [_] => by simp [escalateConformalSet]
  | _ :: b :: rest => by
    simp only [escalateConformalSet]
    cases escalateConformalSet (b :: rest) <;> simp

theorem escalateConformalSet_some_of_ne_nil :
    ∀ {cset : List ConformalStratum}, cset ≠ [] → ∃ esc, escalateConformalSet cset = some esc
  | [], h => absurd rfl h
  | [s], _ => ⟨s, rfl⟩
  | s :: b :: rest, _ => by
    simp only [escalateConformalSet]
    cases escalateConformalSet (b :: rest) with
    | none => exact ⟨s, rfl⟩
    | some r => exact ⟨maxRiskStratum s r, rfl⟩

theorem mem_rank_le_escalated :
    ∀ {cset : List ConformalStratum} {x esc : ConformalStratum},
      x ∈ cset → escalateConformalSet cset = some esc → stratumRiskRank x ≤ stratumRiskRank esc
  | [], _, _, hmem, _ => by cases hmem
  | [s], x, esc, hmem, hesc => by
    simp [escalateConformalSet] at hmem hesc
    subst hmem
    subst hesc
    exact Nat.le_refl _
  | s :: b :: rest, x, esc, hmem, hesc => by
    simp only [escalateConformalSet] at hesc
    have hne : b :: rest ≠ [] := List.cons_ne_nil b rest
    rcases escalateConformalSet_some_of_ne_nil hne with ⟨r, hr⟩
    rw [hr] at hesc
    injection hesc with hesc'
    subst hesc'
    cases hmem with
    | head _ => exact maxRiskStratum_rank_left s r
    | tail _ htail =>
      have hrec := mem_rank_le_escalated htail hr
      have hright := maxRiskStratum_rank_right s r
      omega

theorem quarantined_mem_escalates_to_quarantined
    {cset : List ConformalStratum}
    (hmem : .stratum2QuarantinedMegatheorem ∈ cset) :
    escalateConformalSet cset = some .stratum2QuarantinedMegatheorem := by
  have hne : cset ≠ [] := by
    intro hnil
    rw [hnil] at hmem
    cases hmem
  rcases escalateConformalSet_some_of_ne_nil hne with ⟨esc, hesc⟩
  have hle := mem_rank_le_escalated hmem hesc
  have hmax := stratumRiskRank_le_three esc
  have h3 : stratumRiskRank esc = 3 := by
    change 3 ≤ stratumRiskRank esc at hle
    omega
  have heq := (stratumRiskRank_eq_three_iff esc).mp h3
  subst heq
  exact hesc

/-! ## Stage 2: `Qwen3-8B` Precondition-Discovery `Try-Again@5` & Anti-Cheat Gate -/

inductive PreconditionVerdict where
  | needsPrecondition
  | validAsStated
  | unrepairable
  deriving DecidableEq, Repr

structure PreconditionAttempt where
  attemptIdx                : Nat
  preconditionTag           : Nat
  verdict                   : PreconditionVerdict
  guardsSatisfied           : Bool
  hasCounterexampleWitness  : Bool
  hasVacuousOrBoolSmuggling : Bool
  deriving DecidableEq, Repr

/-- An attempt discharges a `stratum1TacitPrecondition` trap iff:
    1. `1 <= attemptIdx <= 5` (bounded `Try-Again@5` budget),
    2. `hasVacuousOrBoolSmuggling = false` (rejects `False -> ...`, `0 = 1`, `: Bool` smuggling),
    3. `verdict = .needsPrecondition`,
    4. `guardsSatisfied = true` (patched deck/step parameters pass concrete guards),
    5. `hasCounterexampleWitness = true` (exhibits why the unpatched step fails). -/
def isCheatFreeValidAttempt (a : PreconditionAttempt) : Bool :=
  decide (1 ≤ a.attemptIdx ∧ a.attemptIdx ≤ 5) &&
  !a.hasVacuousOrBoolSmuggling &&
  (a.verdict == .needsPrecondition) &&
  a.guardsSatisfied &&
  a.hasCounterexampleWitness

def runTryAgainLoop : Nat → List Nat → List PreconditionAttempt → Option PreconditionAttempt
  | 0, _, _ => none
  | _ + 1, _, [] => none
  | fuel + 1, tabu, a :: rest =>
    if !(tabu.contains a.preconditionTag) && isCheatFreeValidAttempt a then
      some a
    else
      runTryAgainLoop fuel (a.preconditionTag :: tabu) rest

/-- Bounded `K = 5` `Try-Again@5` precondition-discovery rollback evaluator. -/
def runTryAgainAt5 (attempts : List PreconditionAttempt) : Option PreconditionAttempt :=
  runTryAgainLoop 5 [] attempts

theorem runTryAgainLoop_sound :
    ∀ (fuel : Nat) (tabu : List Nat) (attempts : List PreconditionAttempt) (w : PreconditionAttempt),
      runTryAgainLoop fuel tabu attempts = some w →
        w ∈ attempts ∧ isCheatFreeValidAttempt w = true
  | 0, _, _, _, h => by simp [runTryAgainLoop] at h
  | _ + 1, _, [], _, h => by simp [runTryAgainLoop] at h
  | fuel + 1, tabu, a :: rest, w, h => by
    simp only [runTryAgainLoop] at h
    split at h
    · rename_i hcond
      injection h with hw
      subst hw
      simp only [Bool.and_eq_true] at hcond
      exact ⟨List.Mem.head rest, hcond.2⟩
    · have ⟨hmem, hvalid⟩ := runTryAgainLoop_sound fuel (a.preconditionTag :: tabu) rest w h
      exact ⟨List.Mem.tail a hmem, hvalid⟩

theorem runTryAgainAt5_winner_properties {attempts : List PreconditionAttempt} {w : PreconditionAttempt}
    (hw : runTryAgainAt5 attempts = some w) :
    w ∈ attempts ∧
    1 ≤ w.attemptIdx ∧
    w.attemptIdx ≤ 5 ∧
    w.hasVacuousOrBoolSmuggling = false ∧
    w.verdict = .needsPrecondition ∧
    w.guardsSatisfied = true ∧
    w.hasCounterexampleWitness = true := by
  have ⟨hmem, hvalid⟩ := runTryAgainLoop_sound 5 [] attempts w hw
  simp only [isCheatFreeValidAttempt, Bool.and_eq_true, Bool.not_eq_true',
             beq_iff_eq, decide_eq_true_eq] at hvalid
  rcases hvalid with ⟨⟨⟨⟨hbounds, hanti⟩, hverdict⟩, hguards⟩, hcex⟩
  exact ⟨hmem, hbounds.1, hbounds.2, hanti, hverdict, hguards, hcex⟩

theorem runTryAgainLoop_none_of_all_invalid :
    ∀ (fuel : Nat) (tabu : List Nat) (attempts : List PreconditionAttempt),
      (∀ a ∈ attempts, a.hasVacuousOrBoolSmuggling = true ∨ a.guardsSatisfied = false ∨
                       a.hasCounterexampleWitness = false ∨ 5 < a.attemptIdx ∨
                       a.verdict ≠ .needsPrecondition) →
      runTryAgainLoop fuel tabu attempts = none
  | 0, _, _, _ => rfl
  | _ + 1, _, [], _ => rfl
  | fuel + 1, tabu, a :: rest, hall => by
    have ha := hall a (List.Mem.head rest)
    have hinv : isCheatFreeValidAttempt a = false := by
      unfold isCheatFreeValidAttempt
      rcases ha with hcheat | hguard | hcex | hidx | hverd
      · simp [hcheat]
      · simp [hguard]
      · simp [hcex]
      · have hnb : ¬ (1 ≤ a.attemptIdx ∧ a.attemptIdx ≤ 5) := by omega
        simp [hnb]
      · simp [hverd]
    simp only [runTryAgainLoop, hinv, Bool.and_false]
    exact runTryAgainLoop_none_of_all_invalid fuel (a.preconditionTag :: tabu) rest
      (fun x hx => hall x (List.Mem.tail a hx))

/-! ## Stage 3: `ExactRationalWell` Totalization-Free Deck Verifier & Loop Closure -/

structure ExactRationalWell where
  wellId           : Nat
  volNl            : Nat  -- exact integer nanoliters (1 uL = 1000 nL)
  capNl            : Nat  -- well capacity in nanoliters
  deadVolNl        : Nat  -- unrecoverable dead volume in nanoliters
  scaledSoluteFmol : Nat  -- pre-scaled integer femtomoles (eliminating sub-quantum floor loss)
  frozen           : Bool -- internal container thermal state bit
  sealed           : Bool -- internal container vapor-seal state bit
  /-- Accumulated worst-case evaporation (nL). `volNl` stays the upper bound on the liquid in the
      well (used for capacity); `volNl - evapLossNl` is the lower bound (used for aspiration). -/
  evapLossNl       : Nat := 0
  deriving DecidableEq, Repr

structure ExactTransferResult where
  srcAfter           : ExactRationalWell
  dstAfter           : ExactRationalWell
  movedSoluteFmol    : Nat
  euclideanRemainder : Nat
  deriving DecidableEq, Repr

/-- Proof-guarded totalization-free transfer core:
    `hPos : 0 < src.volNl` rules out division by zero,
    `hDead : src.deadVolNl + vNl <= src.volNl` rules out `Nat.sub` underflow on both `volNl` and `scaledSoluteFmol`,
    `hCap : dst.volNl + vNl <= dst.capNl` rules out destination overflow. -/
def exactHalTransferCore
    (src dst : ExactRationalWell)
    (vNl : Nat)
    (_hPos : 0 < src.volNl)
    (_hDead : src.deadVolNl + vNl ≤ src.volNl)
    (_hCap : dst.volNl + vNl ≤ dst.capNl) : ExactTransferResult :=
  let prod := src.scaledSoluteFmol * vNl
  let moved := prod / src.volNl
  let rem := prod % src.volNl
  { srcAfter := { src with volNl := src.volNl - vNl,
                           scaledSoluteFmol := src.scaledSoluteFmol - moved },
    dstAfter := { dst with volNl := dst.volNl + vNl,
                           scaledSoluteFmol := dst.scaledSoluteFmol + moved },
    movedSoluteFmol := moved,
    euclideanRemainder := rem }

/-- Checked `exactHalTransfer` enforcing:
    - positive transfer volume & positive source volume (`0 < vNl`, `0 < src.volNl`),
    - dead-volume reserve (`src.deadVolNl + vNl <= src.volNl`),
    - destination capacity (`dst.volNl + vNl <= dst.capNl`),
    - thawed & unsealed physical state (`!src.frozen && !dst.frozen`, `!src.sealed && !dst.sealed`),
    - sub-quantum solute dropout rejection (`0 < src.scaledSoluteFmol -> 0 < moved`,
      blocking unscaled dilute floor-division `0` solute delivery!). -/
def exactHalTransfer (src dst : ExactRationalWell) (vNl : Nat) : Option ExactTransferResult :=
  if 0 < vNl then
    if hPos : 0 < src.volNl then
      if hDead : src.deadVolNl + vNl ≤ src.volNl then
        if hCap : dst.volNl + vNl ≤ dst.capNl then
          if !src.frozen && !dst.frozen && !src.sealed && !dst.sealed then
            let res := exactHalTransferCore src dst vNl hPos hDead hCap
            if src.scaledSoluteFmol == 0 || decide (0 < res.movedSoluteFmol) then
              some res
            else
              none
          else
            none
        else
          none
      else
        none
    else
      none
  else
    none

theorem moved_solute_le_source_solute (sol v vol : Nat) (hPos : 0 < vol) (hLe : v ≤ vol) :
    (sol * v) / vol ≤ sol := by
  have hmul : sol * v ≤ sol * vol := Nat.mul_le_mul_left sol hLe
  have hdiv : (sol * v) / vol ≤ (sol * vol) / vol := Nat.div_le_div_right hmul
  rw [Nat.mul_div_cancel sol hPos] at hdiv
  exact hdiv

/-- Strict conservation of nanoliter volume & femtomole solute + Euclidean remainder equation
    with zero division-by-zero and zero `Nat.sub` underflow. -/
theorem exact_hal_transfer_conserves_volume_and_solute
    (src dst : ExactRationalWell) (vNl : Nat) (res : ExactTransferResult)
    (ht : exactHalTransfer src dst vNl = some res) :
    0 < vNl ∧
    0 < src.volNl ∧
    src.deadVolNl + vNl ≤ src.volNl ∧
    dst.volNl + vNl ≤ dst.capNl ∧
    src.frozen = false ∧ dst.frozen = false ∧
    src.sealed = false ∧ dst.sealed = false ∧
    (0 < src.scaledSoluteFmol → 0 < res.movedSoluteFmol) ∧
    res.srcAfter.volNl + res.dstAfter.volNl = src.volNl + dst.volNl ∧
    res.srcAfter.scaledSoluteFmol + res.dstAfter.scaledSoluteFmol =
      src.scaledSoluteFmol + dst.scaledSoluteFmol ∧
    res.movedSoluteFmol * src.volNl + res.euclideanRemainder = src.scaledSoluteFmol * vNl ∧
    res.euclideanRemainder < src.volNl ∧
    res.dstAfter.volNl ≤ res.dstAfter.capNl ∧
    res.srcAfter.deadVolNl ≤ res.srcAfter.volNl := by
  unfold exactHalTransfer at ht
  split at ht <;> try contradiction
  rename_i hV
  split at ht <;> try contradiction
  rename_i hPos
  split at ht <;> try contradiction
  rename_i hDead
  split at ht <;> try contradiction
  rename_i hCap
  split at ht <;> try contradiction
  rename_i hFlags
  simp only [] at ht
  split at ht <;> try contradiction
  rename_i hNoDrop
  injection ht with hres
  subst hres
  have hv_le : vNl ≤ src.volNl := by omega
  have hmov_le : (src.scaledSoluteFmol * vNl) / src.volNl ≤ src.scaledSoluteFmol :=
    moved_solute_le_source_solute src.scaledSoluteFmol vNl src.volNl hPos hv_le
  have hdiv_mod := Nat.div_add_mod (src.scaledSoluteFmol * vNl) src.volNl
  have heucl : ((src.scaledSoluteFmol * vNl) / src.volNl) * src.volNl +
      (src.scaledSoluteFmol * vNl) % src.volNl = src.scaledSoluteFmol * vNl := by
    rw [Nat.mul_comm]
    exact hdiv_mod
  have hrem_lt : (src.scaledSoluteFmol * vNl) % src.volNl < src.volNl :=
    Nat.mod_lt (src.scaledSoluteFmol * vNl) hPos
  simp only [Bool.and_eq_true, Bool.not_eq_true'] at hFlags
  rcases hFlags with ⟨⟨⟨hsf, hdf⟩, hss⟩, hds⟩
  have hdrop : 0 < src.scaledSoluteFmol →
      0 < (exactHalTransferCore src dst vNl hPos hDead hCap).movedSoluteFmol := by
    intro hsolPos
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hNoDrop
    rcases hNoDrop with hzero | hposMov
    · omega
    · exact hposMov
  simp only [exactHalTransferCore] at hdrop ⊢
  refine ⟨hV, hPos, hDead, hCap, hsf, hdf, hss, hds, hdrop, ?_, ?_, heucl, hrem_lt, ?_, ?_⟩
  · omega
  · omega
  · omega
  · omega

/-! ### Contrast: Legacy Floor-Division `10 x 10` Solute Dropout vs `ExactRationalWell` Repair -/

/-- Legacy unguarded `Nat` floor-division multi-aliquot delivery trace (mirrors `L4_TwinAndGate.lean:95`). -/
def legacyFloorAliquots : Nat → Nat → Nat → Nat → List Nat
  | 0, _, _, _ => []
  | k + 1, srcVol, srcSol, v =>
    if 0 < srcVol ∧ v ≤ srcVol then
      let moved := (srcSol * v) / srcVol
      let _rem := (srcSol * v) % srcVol
      moved :: legacyFloorAliquots k (srcVol - v) (srcSol - moved) v
    else
      []

/-- Totalization-free `ExactRationalWell` multi-aliquot delivery trace across `k` clean destination wells. -/
def exactRationalAliquots : Nat → ExactRationalWell → ExactRationalWell → Nat → Option (List Nat × ExactRationalWell)
  | 0, src, _, _ => some ([], src)
  | k + 1, src, blankDst, vNl =>
    match exactHalTransfer src blankDst vNl with
    | none => none
    | some res =>
      match exactRationalAliquots k res.srcAfter blankDst vNl with
      | none => none
      | some (rest, finalSrc) => some (res.movedSoluteFmol :: rest, finalSrc)

/-- Contrasts legacy `Nat` floor-division (`0` solute delivered across all `10` aliquots of `10 uL`
    from a `110 uL` dilute stock with `10 uL` dead volume and `1` unscaled pmol) against:
    1. `ExactRationalWell` fail-closed interception of the unscaled `1`-unit stock (`= none`), and
    2. `ExactRationalWell` femtomole-scaled (`1100 fmol` = `1.1 pmol` at `10 fmol/uL`) uniform
       `[100, 100, 100, 100, 100, 100, 100, 100, 100, 100]` delivery across all `10` aliquots
       with exact conservation (`10 * 100 + 100 dead-volume reserve = 1100 fmol`)! -/
theorem legacy_dilute_10step_dropout_blocked_and_repaired :
    let unscaledSrc : ExactRationalWell :=
      { wellId := 1, volNl := 110000, capNl := 200000, deadVolNl := 10000,
        scaledSoluteFmol := 1, frozen := false, sealed := false }
    let prescaledSrc : ExactRationalWell :=
      { wellId := 1, volNl := 110000, capNl := 200000, deadVolNl := 10000,
        scaledSoluteFmol := 1100, frozen := false, sealed := false }
    let blankDst : ExactRationalWell :=
      { wellId := 2, volNl := 0, capNl := 300000, deadVolNl := 5000,
        scaledSoluteFmol := 0, frozen := false, sealed := false }
    legacyFloorAliquots 10 110000 1 10000 = [0, 0, 0, 0, 0, 0, 0, 0, 0, 0] ∧
    exactHalTransfer unscaledSrc blankDst 10000 = none ∧
    exactRationalAliquots 10 prescaledSrc blankDst 10000 =
      some ([100, 100, 100, 100, 100, 100, 100, 100, 100, 100],
            { wellId := 1, volNl := 10000, capNl := 200000, deadVolNl := 10000,
              scaledSoluteFmol := 100, frozen := false, sealed := false }) := by
  decide

/-! ### Multi-Step HAL Deck Schedule (`runExactHalSchedule`) & Inductive Conservation -/

inductive ExactHalStep where
  | pickTip
  | dropTip
  | transfer (srcId dstId vNl : Nat)
  | mix (wellId vNl reps : Nat)
  | sealWell (wellId : Nat)
  | thawWell (wellId : Nat)
  | incubate (wellId tempC durSec : Nat)
  deriving DecidableEq, Repr

structure ExactDeckState where
  wells      : List ExactRationalWell
  tipMounted : Bool
  pipMinNl   : Nat
  pipMaxNl   : Nat
  deriving DecidableEq, Repr

def findExactWell (wid : Nat) : List ExactRationalWell → Option ExactRationalWell
  | [] => none
  | w :: ws => if w.wellId = wid then some w else findExactWell wid ws

def updateExactWell (wid : Nat) (f : ExactRationalWell → ExactRationalWell) :
    List ExactRationalWell → List ExactRationalWell
  | [] => []
  | w :: ws => if w.wellId = wid then f w :: ws else w :: updateExactWell wid f ws

def totalDeckVolNl : List ExactRationalWell → Nat
  | [] => 0
  | w :: ws => w.volNl + totalDeckVolNl ws

def totalDeckSoluteFmol : List ExactRationalWell → Nat
  | [] => 0
  | w :: ws => w.scaledSoluteFmol + totalDeckSoluteFmol ws

def uniqueExactWellIds : List ExactRationalWell → Bool
  | [] => true
  | w :: ws => (findExactWell w.wellId ws).isNone && uniqueExactWellIds ws

def initExactDeckValid (d : ExactDeckState) : Bool :=
  uniqueExactWellIds d.wells &&
  !d.tipMounted &&
  decide (0 < d.pipMinNl ∧ d.pipMinNl ≤ d.pipMaxNl) &&
  d.wells.all (fun w => decide (w.volNl ≤ w.capNl ∧ w.deadVolNl ≤ w.capNl))

/-! ### Evaporation upper bound for incubation (P5)

Physical assumption (discharged outside Lean, by calibration): an open well at `tempC` loses at
most `evapRateCeilingNlPerHour tempC` nL per hour, and a sealed well loses nothing. -/

/-- Conservative evaporation-rate ceiling for one open well, nL per hour, by temperature band. -/
def evapRateCeilingNlPerHour (tempC : Nat) : Nat :=
  if tempC ≤ 30 then 2000 else if tempC ≤ 45 then 5000 else if tempC ≤ 65 then 15000 else 30000

/-- Upper bound on the volume one well loses during an incubation: zero when sealed, otherwise
    `ceil(rate * durSec / 3600)` (the same rounding as the `hi` end of `FuzzyIR.evapInterval`). -/
def evapBoundNl (sealed : Bool) (tempC durSec : Nat) : Nat :=
  if sealed then 0 else (evapRateCeilingNlPerHour tempC * durSec + 3599) / 3600

/-- Soundness of the bound: any loss within the rate ceiling is at most `evapBoundNl`. -/
theorem evapBoundNl_sound (tempC durSec lossNl : Nat)
    (hrate : lossNl * 3600 ≤ evapRateCeilingNlPerHour tempC * durSec) :
    lossNl ≤ evapBoundNl false tempC durSec := by
  unfold evapBoundNl
  simp only [Bool.false_eq_true, ↓reduceIte]
  omega

/-- Record `evNl` more worst-case evaporation on a well (its `volNl` upper bound is unchanged). -/
def addEvapLoss (evNl : Nat) (w : ExactRationalWell) : ExactRationalWell :=
  { w with evapLossNl := w.evapLossNl + evNl }

def stepExactHalDeck (d : ExactDeckState) (st : ExactHalStep) : Option ExactDeckState :=
  match st with
  | .pickTip =>
    if !d.tipMounted then some { d with tipMounted := true } else none
  | .dropTip =>
    if d.tipMounted then some { d with tipMounted := false } else none
  | .transfer srcId dstId vNl =>
    if d.tipMounted && decide (srcId ≠ dstId ∧ d.pipMinNl ≤ vNl ∧ vNl ≤ d.pipMaxNl) then
      match findExactWell srcId d.wells, findExactWell dstId d.wells with
      | some src, some dst =>
        -- Aspiration is checked against the lower bound `volNl - evapLossNl`.
        if src.deadVolNl + src.evapLossNl + vNl ≤ src.volNl then
          match exactHalTransfer src dst vNl with
          | some res =>
            let w1 := updateExactWell srcId (fun _ => res.srcAfter) d.wells
            let w2 := updateExactWell dstId (fun _ => res.dstAfter) w1
            some { d with wells := w2 }
          | none => none
        else
          none
      | _, _ => none
    else
      none
  | .mix wid vNl reps =>
    if d.tipMounted && decide (3 ≤ reps ∧ d.pipMinNl ≤ vNl ∧ vNl ≤ d.pipMaxNl) then
      match findExactWell wid d.wells with
      | some w =>
        if !w.frozen && !w.sealed && decide (w.deadVolNl + w.evapLossNl + vNl ≤ w.volNl) then
          some d
        else
          none
      | none => none
    else
      none
  | .sealWell wid =>
    match findExactWell wid d.wells with
    | some w =>
      if !w.sealed then
        some { d with wells := updateExactWell wid (fun x => { x with sealed := true }) d.wells }
      else
        none
    | none => none
  | .thawWell wid =>
    match findExactWell wid d.wells with
    | some w =>
      if w.frozen then
        some { d with wells := updateExactWell wid (fun x => { x with frozen := false }) d.wells }
      else
        none
    | none => none
  | .incubate wid tempC durSec =>
    match findExactWell wid d.wells with
    | some w =>
      if !w.frozen && decide (0 < durSec ∧ 4 ≤ tempC ∧ tempC ≤ 98) &&
         decide (tempC < 80 ∨ w.sealed = true) &&
         decide (evapBoundNl w.sealed tempC durSec = 0 ∨
                 w.deadVolNl + w.evapLossNl + evapBoundNl w.sealed tempC durSec ≤ w.volNl) then
        some { d with wells := updateExactWell wid (addEvapLoss (evapBoundNl w.sealed tempC durSec)) d.wells }
      else
        none
    | none => none

def runExactHalSteps (d : ExactDeckState) : List ExactHalStep → Option ExactDeckState
  | [] => some d
  | st :: rest =>
    match stepExactHalDeck d st with
    | none => none
    | some d' => runExactHalSteps d' rest

/-- Complete deck schedule verifier: checks initial deck validity, executes every step,
    and requires clean tip disposal (`!finalDeck.tipMounted`) prior to completion. -/
def runExactHalSchedule (d : ExactDeckState) (steps : List ExactHalStep) : Option ExactDeckState :=
  if initExactDeckValid d then
    match runExactHalSteps d steps with
    | some dEnd => if !dEnd.tipMounted then some dEnd else none
    | none => none
  else
    none

theorem findExactWell_update_ne (a b : Nat) (f : ExactRationalWell → ExactRationalWell)
    (hf : ∀ w, (f w).wellId = w.wellId) (hne : a ≠ b) :
    ∀ ws, findExactWell b (updateExactWell a f ws) = findExactWell b ws
  | [] => rfl
  | w :: ws => by
    by_cases hw : w.wellId = a
    · simp [updateExactWell, findExactWell, hw, hf, hne]
    · by_cases hbw : w.wellId = b
      · have hba : b ≠ a := Ne.symm hne
        simp [updateExactWell, findExactWell, hbw, hba]
      · simp [updateExactWell, findExactWell, hw, hbw, findExactWell_update_ne a b f hf hne ws]

theorem totalDeckVolNl_update (wid : Nat) (f : ExactRationalWell → ExactRationalWell)
    (w0 : ExactRationalWell) :
    ∀ ws, findExactWell wid ws = some w0 →
      totalDeckVolNl (updateExactWell wid f ws) + w0.volNl = totalDeckVolNl ws + (f w0).volNl
  | [], h => by simp [findExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findExactWell, hw] at h
      subst h
      simp [updateExactWell, hw, totalDeckVolNl]
      omega
    · simp [findExactWell, hw] at h
      have ih := totalDeckVolNl_update wid f w0 ws h
      simp [updateExactWell, hw, totalDeckVolNl]
      omega

theorem totalDeckSoluteFmol_update (wid : Nat) (f : ExactRationalWell → ExactRationalWell)
    (w0 : ExactRationalWell) :
    ∀ ws, findExactWell wid ws = some w0 →
      totalDeckSoluteFmol (updateExactWell wid f ws) + w0.scaledSoluteFmol =
        totalDeckSoluteFmol ws + (f w0).scaledSoluteFmol
  | [], h => by simp [findExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findExactWell, hw] at h
      subst h
      simp [updateExactWell, hw, totalDeckSoluteFmol]
      omega
    · simp [findExactWell, hw] at h
      have ih := totalDeckSoluteFmol_update wid f w0 ws h
      simp [updateExactWell, hw, totalDeckSoluteFmol]
      omega

theorem findExactWell_wellId {wid : Nat} {w0 : ExactRationalWell} :
    ∀ {ws}, findExactWell wid ws = some w0 → w0.wellId = wid
  | [], h => by simp [findExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findExactWell, hw] at h; subst h; exact hw
    · simp [findExactWell, hw] at h; exact findExactWell_wellId h

theorem findExactWell_mem {wid : Nat} {w0 : ExactRationalWell} :
    ∀ {ws}, findExactWell wid ws = some w0 → w0 ∈ ws
  | [], h => by simp [findExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findExactWell, hw] at h; subst h; exact List.Mem.head ws
    · simp [findExactWell, hw] at h; exact List.Mem.tail w (findExactWell_mem h)

theorem mem_updateExactWell (wid : Nat) (f : ExactRationalWell → ExactRationalWell)
    (x : ExactRationalWell) :
    ∀ ws, x ∈ updateExactWell wid f ws →
      x ∈ ws ∨ ∃ w0, findExactWell wid ws = some w0 ∧ x = f w0
  | [], h => by simp [updateExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [updateExactWell, findExactWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inr rfl
      · exact Or.inl (Or.inr hmem)
    · simp [updateExactWell, findExactWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inl (Or.inl rfl)
      · rcases mem_updateExactWell wid f x ws hmem with h1 | ⟨w0, hf0, rfl⟩
        · exact Or.inl (Or.inr h1)
        · exact Or.inr ⟨w0, hf0, rfl⟩

def AllExactWellsFit (ws : List ExactRationalWell) : Prop :=
  ∀ w ∈ ws, w.volNl ≤ w.capNl

theorem stepExactHalDeck_conserves_and_fits (d d' : ExactDeckState) (st : ExactHalStep)
    (hstep : stepExactHalDeck d st = some d')
    (hfit : AllExactWellsFit d.wells) :
    totalDeckVolNl d'.wells = totalDeckVolNl d.wells ∧
    totalDeckSoluteFmol d'.wells = totalDeckSoluteFmol d.wells ∧
    AllExactWellsFit d'.wells := by
  cases st with
  | pickTip =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    exact ⟨rfl, rfl, hfit⟩
  | dropTip =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    exact ⟨rfl, rfl, hfit⟩
  | mix wid vNl reps =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      exact ⟨rfl, rfl, hfit⟩
  | incubate wid tempC durSec =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      have hv := totalDeckVolNl_update wid (addEvapLoss (evapBoundNl w.sealed tempC durSec)) w d.wells hfw
      have hs := totalDeckSoluteFmol_update wid (addEvapLoss (evapBoundNl w.sealed tempC durSec)) w d.wells hfw
      simp only [addEvapLoss] at hv hs
      refine ⟨by dsimp only; omega, by dsimp only; omega, ?_⟩
      intro x hx
      rcases mem_updateExactWell wid _ x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hfit x hx0
      · exact hfit w0 (findExactWell_mem hw0)
  | sealWell wid =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      have hv := totalDeckVolNl_update wid (fun x => { x with sealed := true }) w d.wells hfw
      have hs := totalDeckSoluteFmol_update wid (fun x => { x with sealed := true }) w d.wells hfw
      simp at hv hs
      refine ⟨by omega, by omega, ?_⟩
      intro x hx
      rcases mem_updateExactWell wid (fun x => { x with sealed := true }) x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hfit x hx0
      · exact hfit w0 (findExactWell_mem hw0)
  | thawWell wid =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      have hv := totalDeckVolNl_update wid (fun x => { x with frozen := false }) w d.wells hfw
      have hs := totalDeckSoluteFmol_update wid (fun x => { x with frozen := false }) w d.wells hfw
      simp at hv hs
      refine ⟨by omega, by omega, ?_⟩
      intro x hx
      rcases mem_updateExactWell wid (fun x => { x with frozen := false }) x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hfit x hx0
      · exact hfit w0 (findExactWell_mem hw0)
  | transfer srcId dstId vNl =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    rename_i hpre
    have hne : srcId ≠ dstId := by
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre
      exact hpre.2.1
    cases hsrc : findExactWell srcId d.wells with
    | none => simp [hsrc] at hstep
    | some src =>
      cases hdst : findExactWell dstId d.wells with
      | none => simp [hsrc, hdst] at hstep
      | some dst =>
        simp only [hsrc, hdst] at hstep
        split at hstep <;> try contradiction
        cases htr : exactHalTransfer src dst vNl with
        | none => simp [htr] at hstep
        | some res =>
          simp only [htr, Option.some.injEq] at hstep
          subst hstep
          have hcons := exact_hal_transfer_conserves_volume_and_solute src dst vNl res htr
          have htr_copy := htr
          unfold exactHalTransfer at htr_copy
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          simp only [] at htr_copy
          split at htr_copy <;> try contradiction
          injection htr_copy with hres_def
          have hsrc_id : res.srcAfter.wellId = srcId := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
            exact findExactWell_wellId hsrc
          have hsrc_fit : res.srcAfter.volNl ≤ res.srcAfter.capNl := by
            have hsrc0 : src.volNl ≤ src.capNl := hfit src (findExactWell_mem hsrc)
            rw [← hres_def]
            simp only [exactHalTransferCore]
            omega
          let fSrc : ExactRationalWell → ExactRationalWell :=
            fun w => if w.wellId = srcId then res.srcAfter else w
          have heq_u1 : ∀ (ws : List ExactRationalWell),
              updateExactWell srcId (fun _ => res.srcAfter) ws =
              updateExactWell srcId fSrc ws := by
            intro ws
            induction ws with
            | nil => rfl
            | cons w ws ih =>
              by_cases hw : w.wellId = srcId
              · simp [updateExactWell, fSrc, hw]
              · simp [updateExactWell, hw, ih]
          have hfSrc_id : ∀ w, (fSrc w).wellId = w.wellId := by
            intro w
            by_cases hw : w.wellId = srcId
            · simp [fSrc, hw, hsrc_id]
            · simp [fSrc, hw]
          have hdst2 : findExactWell dstId
              (updateExactWell srcId (fun _ => res.srcAfter) d.wells) = some dst := by
            rw [heq_u1 d.wells, findExactWell_update_ne srcId dstId fSrc hfSrc_id hne]
            exact hdst
          have hv1 := totalDeckVolNl_update srcId (fun _ => res.srcAfter) src d.wells hsrc
          have hv2 := totalDeckVolNl_update dstId (fun _ => res.dstAfter) dst
                        (updateExactWell srcId (fun _ => res.srcAfter) d.wells) hdst2
          have hs1 := totalDeckSoluteFmol_update srcId (fun _ => res.srcAfter) src d.wells hsrc
          have hs2 := totalDeckSoluteFmol_update dstId (fun _ => res.dstAfter) dst
                        (updateExactWell srcId (fun _ => res.srcAfter) d.wells) hdst2
          have hv_eq : res.srcAfter.volNl + res.dstAfter.volNl = src.volNl + dst.volNl :=
            hcons.2.2.2.2.2.2.2.2.2.1
          have hs_eq : res.srcAfter.scaledSoluteFmol + res.dstAfter.scaledSoluteFmol =
              src.scaledSoluteFmol + dst.scaledSoluteFmol :=
            hcons.2.2.2.2.2.2.2.2.2.2.1
          have hdst_fit : res.dstAfter.volNl ≤ res.dstAfter.capNl :=
            hcons.2.2.2.2.2.2.2.2.2.2.2.2.2.1
          dsimp only []
          refine ⟨by omega, by omega, ?_⟩
          intro x hx
          rcases mem_updateExactWell dstId (fun _ => res.dstAfter) x _ hx with hx1 | ⟨_, _, rfl⟩
          · rcases mem_updateExactWell srcId (fun _ => res.srcAfter) x d.wells hx1 with hx0 | ⟨_, _, rfl⟩
            · exact hfit x hx0
            · exact hsrc_fit
          · exact hdst_fit

theorem runExactHalSteps_conserves_and_fits :
    ∀ (steps : List ExactHalStep) (d dEnd : ExactDeckState),
      runExactHalSteps d steps = some dEnd →
      AllExactWellsFit d.wells →
      totalDeckVolNl dEnd.wells = totalDeckVolNl d.wells ∧
      totalDeckSoluteFmol dEnd.wells = totalDeckSoluteFmol d.wells ∧
      AllExactWellsFit dEnd.wells
  | [], d, dEnd, hrun, hfit => by
    simp [runExactHalSteps] at hrun
    subst hrun
    exact ⟨rfl, rfl, hfit⟩
  | st :: rest, d, dEnd, hrun, hfit => by
    simp only [runExactHalSteps] at hrun
    cases hst : stepExactHalDeck d st with
    | none => simp [hst] at hrun
    | some d' =>
      simp only [hst] at hrun
      have ⟨hv1, hs1, hfit1⟩ := stepExactHalDeck_conserves_and_fits d d' st hst hfit
      have ⟨hv2, hs2, hfit2⟩ := runExactHalSteps_conserves_and_fits rest d' dEnd hrun hfit1
      exact ⟨by omega, by omega, hfit2⟩

theorem run_exact_hal_schedule_conserves_deck_volume_and_solute
    (d dEnd : ExactDeckState) (steps : List ExactHalStep)
    (hsched : runExactHalSchedule d steps = some dEnd) :
    totalDeckVolNl dEnd.wells = totalDeckVolNl d.wells ∧
    totalDeckSoluteFmol dEnd.wells = totalDeckSoluteFmol d.wells ∧
    AllExactWellsFit dEnd.wells ∧
    dEnd.tipMounted = false := by
  unfold runExactHalSchedule at hsched
  split at hsched <;> try contradiction
  rename_i hinit
  cases hrun : runExactHalSteps d steps with
  | none => simp [hrun] at hsched
  | some dMid =>
    simp only [hrun] at hsched
    split at hsched <;> try contradiction
    rename_i htip
    injection hsched with hend
    subst hend
    have hfit0 : AllExactWellsFit d.wells := by
      unfold initExactDeckValid at hinit
      simp only [Bool.and_eq_true, List.all_eq_true, decide_eq_true_eq] at hinit
      intro w hw
      exact (hinit.2 w hw).1
    have ⟨hv, hs, hfitEnd⟩ := runExactHalSteps_conserves_and_fits steps d dMid hrun hfit0
    simp only [Bool.not_eq_true'] at htip
    exact ⟨hv, hs, hfitEnd, htip⟩

/-! ### P5: Evaporation-Aware Conservation (volume non-increasing, bounded below by dead volume)

`volNl` is an upper bound on the liquid in each well and is conserved exactly (theorem above).
`evapLossNl` accumulates the worst-case evaporation bound, so `volNl - evapLossNl` is a lower
bound. The facts below show that the lower-bound deck volume never increases, that every well's
recorded evaporation stays within its volume, and that an accepted incubation leaves the
incubated well's lower bound at or above its dead volume. -/

def totalDeckEvapNl : List ExactRationalWell → Nat
  | [] => 0
  | w :: ws => w.evapLossNl + totalDeckEvapNl ws

theorem totalDeckEvapNl_update (wid : Nat) (f : ExactRationalWell → ExactRationalWell)
    (w0 : ExactRationalWell) :
    ∀ ws, findExactWell wid ws = some w0 →
      totalDeckEvapNl (updateExactWell wid f ws) + w0.evapLossNl =
        totalDeckEvapNl ws + (f w0).evapLossNl
  | [], h => by simp [findExactWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findExactWell, hw] at h
      subst h
      simp [updateExactWell, hw, totalDeckEvapNl]
      omega
    · simp [findExactWell, hw] at h
      have ih := totalDeckEvapNl_update wid f w0 ws h
      simp [updateExactWell, hw, totalDeckEvapNl]
      omega

/-- Every well's recorded evaporation is within its (upper-bound) volume. -/
def AllEvapWithinVol (ws : List ExactRationalWell) : Prop :=
  ∀ w ∈ ws, w.evapLossNl ≤ w.volNl

theorem stepExactHalDeck_evap_sound (d d' : ExactDeckState) (st : ExactHalStep)
    (hstep : stepExactHalDeck d st = some d')
    (hinv : AllEvapWithinVol d.wells) :
    AllEvapWithinVol d'.wells ∧ totalDeckEvapNl d.wells ≤ totalDeckEvapNl d'.wells := by
  cases st with
  | pickTip =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    exact ⟨hinv, Nat.le_refl _⟩
  | dropTip =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    exact ⟨hinv, Nat.le_refl _⟩
  | mix wid vNl reps =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      exact ⟨hinv, Nat.le_refl _⟩
  | incubate wid tempC durSec =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      rename_i hguard
      injection hstep with hstep
      subst hstep
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hguard
      have hev := hguard.2
      have hw := hinv w (findExactWell_mem hfw)
      have he := totalDeckEvapNl_update wid (addEvapLoss (evapBoundNl w.sealed tempC durSec)) w d.wells hfw
      simp only [addEvapLoss] at he
      refine ⟨?_, by dsimp only; omega⟩
      intro x hx
      rcases mem_updateExactWell wid _ x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hinv x hx0
      · rw [hfw] at hw0
        cases hw0
        simp only [addEvapLoss]
        rcases hev with h0 | hle
        · omega
        · omega
  | sealWell wid =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      have he := totalDeckEvapNl_update wid (fun x => { x with sealed := true }) w d.wells hfw
      simp at he
      refine ⟨?_, by dsimp only; omega⟩
      intro x hx
      rcases mem_updateExactWell wid (fun x => { x with sealed := true }) x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hinv x hx0
      · exact hinv w0 (findExactWell_mem hw0)
  | thawWell wid =>
    simp only [stepExactHalDeck] at hstep
    cases hfw : findExactWell wid d.wells with
    | none => simp [hfw] at hstep
    | some w =>
      rw [hfw] at hstep
      simp only [] at hstep
      split at hstep <;> try contradiction
      injection hstep with hstep
      subst hstep
      have he := totalDeckEvapNl_update wid (fun x => { x with frozen := false }) w d.wells hfw
      simp at he
      refine ⟨?_, by dsimp only; omega⟩
      intro x hx
      rcases mem_updateExactWell wid (fun x => { x with frozen := false }) x d.wells hx with hx0 | ⟨w0, hw0, rfl⟩
      · exact hinv x hx0
      · exact hinv w0 (findExactWell_mem hw0)
  | transfer srcId dstId vNl =>
    simp only [stepExactHalDeck] at hstep
    split at hstep <;> try contradiction
    rename_i hpre
    have hne : srcId ≠ dstId := by
      simp only [Bool.and_eq_true, decide_eq_true_eq] at hpre
      exact hpre.2.1
    cases hsrc : findExactWell srcId d.wells with
    | none => simp [hsrc] at hstep
    | some src =>
      cases hdst : findExactWell dstId d.wells with
      | none => simp [hsrc, hdst] at hstep
      | some dst =>
        simp only [hsrc, hdst] at hstep
        split at hstep <;> try contradiction
        rename_i hlo
        cases htr : exactHalTransfer src dst vNl with
        | none => simp [htr] at hstep
        | some res =>
          simp only [htr, Option.some.injEq] at hstep
          subst hstep
          have htr_copy := htr
          unfold exactHalTransfer at htr_copy
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          split at htr_copy <;> try contradiction
          simp only [] at htr_copy
          split at htr_copy <;> try contradiction
          injection htr_copy with hres_def
          have hsrc_id : res.srcAfter.wellId = srcId := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
            exact findExactWell_wellId hsrc
          have hsrc_ev : res.srcAfter.evapLossNl = src.evapLossNl := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
          have hsrc_vol : res.srcAfter.volNl = src.volNl - vNl := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
          have hdst_ev : res.dstAfter.evapLossNl = dst.evapLossNl := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
          have hdst_vol : res.dstAfter.volNl = dst.volNl + vNl := by
            rw [← hres_def]
            simp only [exactHalTransferCore]
          let fSrc : ExactRationalWell → ExactRationalWell :=
            fun w => if w.wellId = srcId then res.srcAfter else w
          have heq_u1 : ∀ (ws : List ExactRationalWell),
              updateExactWell srcId (fun _ => res.srcAfter) ws =
              updateExactWell srcId fSrc ws := by
            intro ws
            induction ws with
            | nil => rfl
            | cons w ws ih =>
              by_cases hw : w.wellId = srcId
              · simp [updateExactWell, fSrc, hw]
              · simp [updateExactWell, hw, ih]
          have hfSrc_id : ∀ w, (fSrc w).wellId = w.wellId := by
            intro w
            by_cases hw : w.wellId = srcId
            · simp [fSrc, hw, hsrc_id]
            · simp [fSrc, hw]
          have hdst2 : findExactWell dstId
              (updateExactWell srcId (fun _ => res.srcAfter) d.wells) = some dst := by
            rw [heq_u1 d.wells, findExactWell_update_ne srcId dstId fSrc hfSrc_id hne]
            exact hdst
          have he1 := totalDeckEvapNl_update srcId (fun _ => res.srcAfter) src d.wells hsrc
          have he2 := totalDeckEvapNl_update dstId (fun _ => res.dstAfter) dst
                        (updateExactWell srcId (fun _ => res.srcAfter) d.wells) hdst2
          have hdst_inv := hinv dst (findExactWell_mem hdst)
          dsimp only []
          refine ⟨?_, by omega⟩
          intro x hx
          rcases mem_updateExactWell dstId (fun _ => res.dstAfter) x _ hx with hx1 | ⟨_, _, rfl⟩
          · rcases mem_updateExactWell srcId (fun _ => res.srcAfter) x d.wells hx1 with hx0 | ⟨_, _, rfl⟩
            · exact hinv x hx0
            · show res.srcAfter.evapLossNl ≤ res.srcAfter.volNl
              omega
          · show res.dstAfter.evapLossNl ≤ res.dstAfter.volNl
            omega

theorem runExactHalSteps_evap_sound :
    ∀ (steps : List ExactHalStep) (d dEnd : ExactDeckState),
      runExactHalSteps d steps = some dEnd →
      AllEvapWithinVol d.wells →
      AllEvapWithinVol dEnd.wells ∧ totalDeckEvapNl d.wells ≤ totalDeckEvapNl dEnd.wells
  | [], d, dEnd, hrun, hinv => by
    simp [runExactHalSteps] at hrun
    subst hrun
    exact ⟨hinv, Nat.le_refl _⟩
  | st :: rest, d, dEnd, hrun, hinv => by
    simp only [runExactHalSteps] at hrun
    cases hst : stepExactHalDeck d st with
    | none => simp [hst] at hrun
    | some d' =>
      simp only [hst] at hrun
      have ⟨hinv1, hle1⟩ := stepExactHalDeck_evap_sound d d' st hst hinv
      have ⟨hinv2, hle2⟩ := runExactHalSteps_evap_sound rest d' dEnd hrun hinv1
      exact ⟨hinv2, Nat.le_trans hle1 hle2⟩

/-- P5 (weaker conservation with evaporation): along any accepted schedule the upper-bound deck
    volume is conserved, the recorded evaporation never decreases, so the lower-bound deck volume
    `totalDeckVolNl - totalDeckEvapNl` is non-increasing, and no well records more evaporation
    than it holds. -/
theorem run_exact_hal_schedule_volume_nonincreasing_with_evaporation
    (d dEnd : ExactDeckState) (steps : List ExactHalStep)
    (hsched : runExactHalSchedule d steps = some dEnd)
    (hinv : AllEvapWithinVol d.wells) :
    totalDeckVolNl dEnd.wells = totalDeckVolNl d.wells ∧
    totalDeckVolNl dEnd.wells - totalDeckEvapNl dEnd.wells ≤
      totalDeckVolNl d.wells - totalDeckEvapNl d.wells ∧
    AllEvapWithinVol dEnd.wells := by
  have hcons := run_exact_hal_schedule_conserves_deck_volume_and_solute d dEnd steps hsched
  unfold runExactHalSchedule at hsched
  split at hsched <;> try contradiction
  cases hrun : runExactHalSteps d steps with
  | none => simp [hrun] at hsched
  | some dMid =>
    simp only [hrun] at hsched
    split at hsched <;> try contradiction
    injection hsched with hend
    subst hend
    have ⟨hinvEnd, hle⟩ := runExactHalSteps_evap_sound steps d dMid hrun hinv
    exact ⟨hcons.1, by omega, hinvEnd⟩

/-- P5 (dead-volume floor): an accepted incubation either records no evaporation (sealed well or
    zero bound) or leaves the well's lower-bound volume at or above its dead volume. -/
theorem incubate_respects_dead_volume_floor
    (d d' : ExactDeckState) (wid tempC durSec : Nat) (w : ExactRationalWell)
    (hfw : findExactWell wid d.wells = some w)
    (hstep : stepExactHalDeck d (.incubate wid tempC durSec) = some d') :
    evapBoundNl w.sealed tempC durSec = 0 ∨
    w.deadVolNl ≤ w.volNl - (w.evapLossNl + evapBoundNl w.sealed tempC durSec) := by
  simp only [stepExactHalDeck, hfw] at hstep
  split at hstep <;> try contradiction
  rename_i hguard
  simp only [Bool.and_eq_true, decide_eq_true_eq] at hguard
  rcases hguard.2 with h0 | hle
  · exact Or.inl h0
  · exact Or.inr (by omega)

/-- A sealed well never records evaporation. -/
theorem sealed_incubation_records_no_evaporation (tempC durSec : Nat) :
    evapBoundNl true tempC durSec = 0 := rfl

/-! ### P6: Residual Tip Film

The metered model above ends every schedule with an empty tip. Physically a dispense can leave
a wetting film on the tip wall. This model makes that film explicit: each dispense leaves a
film `retainNl ≤ epsNl` (the calibrated film tolerance, an assumption discharged outside Lean),
the previous film is re-entrained into the next dispense, and a dropped tip discards its film
as waste. The facts below replace "tip volume = 0 at drop" by "residual at drop ≤ epsNl", with
exact conservation of deck + tip + film + waste. -/

structure FilmTipState where
  deckNl    : Nat  -- liquid on the deck (all wells together)
  carriedNl : Nat  -- metered liquid inside the tip
  filmNl    : Nat  -- film on the tip wall after the last dispense
  wasteNl   : Nat  -- film discarded with dropped tips
  deriving DecidableEq, Repr

inductive FilmStep where
  | aspirate (vNl : Nat)
  | dispense (vNl retainNl : Nat)
  | dropTip
  deriving DecidableEq, Repr

def stepFilm (epsNl : Nat) (s : FilmTipState) : FilmStep → Option FilmTipState
  | .aspirate v =>
    if v ≤ s.deckNl then some { s with deckNl := s.deckNl - v, carriedNl := s.carriedNl + v } else none
  | .dispense v r =>
    if v ≤ s.carriedNl ∧ r ≤ epsNl ∧ r ≤ v + s.filmNl then
      some { s with deckNl := s.deckNl + (v + s.filmNl - r), carriedNl := s.carriedNl - v, filmNl := r }
    else none
  | .dropTip =>
    if s.carriedNl = 0 then some { s with filmNl := 0, wasteNl := s.wasteNl + s.filmNl } else none

def runFilm (epsNl : Nat) (s : FilmTipState) : List FilmStep → Option FilmTipState
  | [] => some s
  | st :: rest =>
    match stepFilm epsNl s st with
    | none => none
    | some s' => runFilm epsNl s' rest

def filmTotalNl (s : FilmTipState) : Nat := s.deckNl + s.carriedNl + s.filmNl + s.wasteNl

theorem stepFilm_sound (epsNl : Nat) (s s' : FilmTipState) (st : FilmStep)
    (hstep : stepFilm epsNl s st = some s') (hfilm : s.filmNl ≤ epsNl) :
    filmTotalNl s' = filmTotalNl s ∧ s'.filmNl ≤ epsNl ∧
    (st = .dropTip → s'.wasteNl - s.wasteNl ≤ epsNl) := by
  cases st with
  | aspirate v =>
    simp only [stepFilm] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    simp only [filmTotalNl]
    refine ⟨by omega, hfilm, by intro h; cases h⟩
  | dispense v r =>
    simp only [stepFilm] at hstep
    split at hstep <;> try contradiction
    rename_i hg
    injection hstep with hstep
    subst hstep
    simp only [filmTotalNl]
    refine ⟨by omega, hg.2.1, by intro h; cases h⟩
  | dropTip =>
    simp only [stepFilm] at hstep
    split at hstep <;> try contradiction
    injection hstep with hstep
    subst hstep
    simp only [filmTotalNl]
    refine ⟨by omega, Nat.zero_le _, fun _ => by omega⟩

/-- P6: along any accepted film run the total is conserved, the film never exceeds `epsNl`, and
    so every dropped tip discards a residual of at most `epsNl` (instead of exactly zero). -/
theorem runFilm_residual_bounded (epsNl : Nat) :
    ∀ (steps : List FilmStep) (s sEnd : FilmTipState),
      runFilm epsNl s steps = some sEnd → s.filmNl ≤ epsNl →
      filmTotalNl sEnd = filmTotalNl s ∧ sEnd.filmNl ≤ epsNl
  | [], s, sEnd, hrun, hfilm => by
    simp [runFilm] at hrun
    subst hrun
    exact ⟨rfl, hfilm⟩
  | st :: rest, s, sEnd, hrun, hfilm => by
    simp only [runFilm] at hrun
    cases hst : stepFilm epsNl s st with
    | none => simp [hst] at hrun
    | some s' =>
      simp only [hst] at hrun
      have ⟨ht1, hf1, _⟩ := stepFilm_sound epsNl s s' st hst hfilm
      have ⟨ht2, hf2⟩ := runFilm_residual_bounded epsNl rest s' sEnd hrun hf1
      exact ⟨by rw [ht2, ht1], hf2⟩

/-- P6: each accepted dispense delivers between `v - epsNl` and `v + epsNl` to the deck. -/
theorem dispense_delivery_within_film_tolerance (epsNl v r : Nat) (s s' : FilmTipState)
    (hstep : stepFilm epsNl s (.dispense v r) = some s') (hfilm : s.filmNl ≤ epsNl) :
    s.deckNl + v ≤ s'.deckNl + epsNl ∧ s'.deckNl ≤ s.deckNl + v + epsNl := by
  simp only [stepFilm] at hstep
  split at hstep <;> try contradiction
  rename_i hg
  injection hstep with hstep
  subst hstep
  dsimp only
  omega

/-! ### Empirical Stratum-3 Wet-Lab Readout Certificate & End-to-End Hardware Dispatch Gate -/

/-- Quantitative post-readout wet-lab certificate for `stratum3EmpiricalWetLabOracle` steps:
    uses integer permille instrument signals and replicate count `>= 2` rather than
    hallucinated `: Bool` biological truth stand-ins. -/
structure EmpiricalReadoutCertificate where
  replicateCount                : Nat
  positiveControlSignalPermille : Nat
  minPositiveSignalPermille     : Nat
  negativeBlankSignalPermille   : Nat
  maxNegativeBlankPermille      : Nat
  hmacAuthentic                 : Bool
  deriving DecidableEq, Repr

def positiveControlPassed (c : EmpiricalReadoutCertificate) : Bool :=
  decide (0 < c.minPositiveSignalPermille ∧ c.minPositiveSignalPermille ≤ c.positiveControlSignalPermille)

def negativeControlPassed (c : EmpiricalReadoutCertificate) : Bool :=
  decide (c.negativeBlankSignalPermille ≤ c.maxNegativeBlankPermille ∧
          c.maxNegativeBlankPermille < c.minPositiveSignalPermille)

def validEmpiricalReadout (c : EmpiricalReadoutCertificate) : Bool :=
  decide (2 ≤ c.replicateCount) &&
  positiveControlPassed c &&
  negativeControlPassed c &&
  c.hmacAuthentic

inductive EpistemicClaimBadge where
  | deductiveKernelTruth
  | preconditionRepairedDeductive
  | empiricalWetLabBounded
  deriving DecidableEq, Repr

inductive SafeHoldReason where
  | emptyConformalPredictionSet
  | quarantinedMegatheoremStratum2
  | tryAgainAt5ExhaustedOrCheating
  | exactRationalDeckGateViolation
  | missingOrFailedEmpiricalReadout
  deriving DecidableEq, Repr

structure PreHardwareDispatchPacket where
  conformalSet        : List ConformalStratum
  attempts            : List PreconditionAttempt
  initialDeck         : ExactDeckState
  halSteps            : List ExactHalStep
  empiricalReadout    : Option EmpiricalReadoutCertificate
  requireLoopClosure  : Bool := true
  deriving DecidableEq, Repr

structure DispatchCertificate where
  escalatedStratum    : ConformalStratum
  repairedAttempt     : Option PreconditionAttempt
  finalDeck           : ExactDeckState
  claimBadge          : EpistemicClaimBadge
  loopClosedByReadout : Bool
  deriving DecidableEq, Repr

inductive HardwareDispatchDecision where
  | authorized (cert : DispatchCertificate)
  | safeHold (reason : SafeHoldReason)
  deriving DecidableEq, Repr

/-- Master 3-stage pre-hardware safety gate:
    1. Escalates `packet.conformalSet` fail-closed; blocks empty sets or any set containing
       `.stratum2QuarantinedMegatheorem`.
    2. Whenever `.stratum1TacitPrecondition ∈ packet.conformalSet`, requires `runTryAgainAt5`
       to succeed within `<= 5` cheat-free attempts.
    3. Verifies the `ExactRationalWell` HAL schedule (`runExactHalSchedule`) for volume &
       femtomole solute conservation, capacity, dead-volume, thaw, seal, and terminal tip drop.
    4. Whenever `.stratum3EmpiricalWetLabOracle ∈ packet.conformalSet`, never claims
       `.deductiveKernelTruth` (assigns `.empiricalWetLabBounded`), and when closing the
       loop (`requireLoopClosure = true`) requires a valid `EmpiricalReadoutCertificate`
       (`replicateCount >= 2`, passing positive & negative controls, authentic HMAC). -/
def authorizeHardwareDispatch (packet : PreHardwareDispatchPacket) : HardwareDispatchDecision :=
  match escalateConformalSet packet.conformalSet with
  | none => .safeHold .emptyConformalPredictionSet
  | some .stratum2QuarantinedMegatheorem => .safeHold .quarantinedMegatheoremStratum2
  | some esc =>
    let needsS1 := packet.conformalSet.contains .stratum1TacitPrecondition
    let needsS3 := packet.conformalSet.contains .stratum3EmpiricalWetLabOracle
    match (if needsS1 then
             match runTryAgainAt5 packet.attempts with
             | some w => some (some w)
             | none   => none
           else
             some none) with
    | none => .safeHold .tryAgainAt5ExhaustedOrCheating
    | some s1WinnerOpt =>
      match runExactHalSchedule packet.initialDeck packet.halSteps with
      | none => .safeHold .exactRationalDeckGateViolation
      | some finalDeck =>
        if needsS3 then
          if packet.requireLoopClosure then
            match packet.empiricalReadout with
            | some ro =>
              if validEmpiricalReadout ro then
                .authorized { escalatedStratum := esc,
                              repairedAttempt := s1WinnerOpt,
                              finalDeck := finalDeck,
                              claimBadge := .empiricalWetLabBounded,
                              loopClosedByReadout := true }
              else
                .safeHold .missingOrFailedEmpiricalReadout
            | none => .safeHold .missingOrFailedEmpiricalReadout
          else
            .authorized { escalatedStratum := esc,
                          repairedAttempt := s1WinnerOpt,
                          finalDeck := finalDeck,
                          claimBadge := .empiricalWetLabBounded,
                          loopClosedByReadout := false }
        else
          let badge : EpistemicClaimBadge :=
            if needsS1 then .preconditionRepairedDeductive else .deductiveKernelTruth
          .authorized { escalatedStratum := esc,
                        repairedAttempt := s1WinnerOpt,
                        finalDeck := finalDeck,
                        claimBadge := badge,
                        loopClosedByReadout := true }

/-! ## Master Safety & Non-Vacuity Theorems -/

/-- Stage 1 Theorem: If `.stratum2QuarantinedMegatheorem` appears anywhere in the
    conformal prediction set `C_alpha`, hardware dispatch is NEVER authorized! -/
theorem quarantined_in_conformal_set_always_blocks
    (packet : PreHardwareDispatchPacket)
    (hmem : .stratum2QuarantinedMegatheorem ∈ packet.conformalSet) :
    authorizeHardwareDispatch packet = .safeHold .quarantinedMegatheoremStratum2 ∧
    (∀ cert, authorizeHardwareDispatch packet ≠ .authorized cert) := by
  have hesc := quarantined_mem_escalates_to_quarantined hmem
  have hauth : authorizeHardwareDispatch packet = .safeHold .quarantinedMegatheoremStratum2 := by
    unfold authorizeHardwareDispatch
    rw [hesc]
  refine ⟨hauth, ?_⟩
  intro cert hcontra
  rw [hauth] at hcontra
  contradiction

/-- Stage 2 Theorem: Any attempt with `hasVacuousOrBoolSmuggling = true` is rejected by
    `runTryAgainAt5`, and if all `<= 5` attempts cheat or fail to satisfy the missing
    precondition on a `stratum1TacitPrecondition` step, `authorizeHardwareDispatch` returns
    `.safeHold` (never `.authorized`). -/
theorem cheating_or_exhausted_try_again_never_dispatches
    (packet : PreHardwareDispatchPacket)
    (hs1 : .stratum1TacitPrecondition ∈ packet.conformalSet)
    (hallFail : ∀ a ∈ packet.attempts,
      a.hasVacuousOrBoolSmuggling = true ∨ a.guardsSatisfied = false ∨
      a.hasCounterexampleWitness = false ∨ 5 < a.attemptIdx ∨
      a.verdict ≠ .needsPrecondition) :
    (∀ w, runTryAgainAt5 packet.attempts = some w → w.hasVacuousOrBoolSmuggling = false) ∧
    runTryAgainAt5 packet.attempts = none ∧
    (∃ reason, authorizeHardwareDispatch packet = .safeHold reason) ∧
    (∀ cert, authorizeHardwareDispatch packet ≠ .authorized cert) := by
  have hnoCheat : ∀ w, runTryAgainAt5 packet.attempts = some w →
      w.hasVacuousOrBoolSmuggling = false :=
    fun w hw => (runTryAgainAt5_winner_properties hw).2.2.2.1
  have hnone : runTryAgainAt5 packet.attempts = none :=
    runTryAgainLoop_none_of_all_invalid 5 [] packet.attempts hallFail
  have hhold : ∃ reason, authorizeHardwareDispatch packet = .safeHold reason := by
    unfold authorizeHardwareDispatch
    cases hesc : escalateConformalSet packet.conformalSet with
    | none => exact ⟨.emptyConformalPredictionSet, rfl⟩
    | some esc =>
      cases esc <;> simp [hs1, hnone]
  rcases hhold with ⟨reason, hreason⟩
  refine ⟨hnoCheat, hnone, ⟨reason, hreason⟩, ?_⟩
  intro cert hcontra
  rw [hreason] at hcontra
  contradiction

/-- Stage 3 Stratum-3 Theorem: Any `.stratum3EmpiricalWetLabOracle` step never claims
    `.deductiveKernelTruth`, and when closing the loop (`requireLoopClosure = true`),
    requires a valid `EmpiricalReadoutCertificate` with `replicateCount >= 2` and
    passing quantitative positive/negative controls. -/
theorem empirical_stratum3_requires_wetlab_readout_before_continuation
    (packet : PreHardwareDispatchPacket) (cert : DispatchCertificate)
    (hs3 : .stratum3EmpiricalWetLabOracle ∈ packet.conformalSet)
    (hauth : authorizeHardwareDispatch packet = .authorized cert) :
    cert.claimBadge = .empiricalWetLabBounded ∧
    cert.claimBadge ≠ .deductiveKernelTruth ∧
    (packet.requireLoopClosure = true →
      ∃ ro : EmpiricalReadoutCertificate,
        packet.empiricalReadout = some ro ∧
        2 ≤ ro.replicateCount ∧
        positiveControlPassed ro = true ∧
        negativeControlPassed ro = true ∧
        ro.hmacAuthentic = true ∧
        cert.loopClosedByReadout = true) := by
  have hcontains3 : packet.conformalSet.contains .stratum3EmpiricalWetLabOracle = true :=
    List.contains_iff_mem.mpr hs3
  unfold authorizeHardwareDispatch at hauth
  cases hesc : escalateConformalSet packet.conformalSet with
  | none => simp [hesc] at hauth
  | some esc =>
    rw [hesc] at hauth
    cases esc with
    | stratum2QuarantinedMegatheorem => simp at hauth
    | stratum0Deductive | stratum1TacitPrecondition | stratum3EmpiricalWetLabOracle =>
      simp only [hcontains3, ↓reduceIte] at hauth
      split at hauth <;> try contradiction
      split at hauth <;> try contradiction
      cases hloop : packet.requireLoopClosure
      · simp only [hloop, Bool.false_eq_true, ↓reduceIte, HardwareDispatchDecision.authorized.injEq] at hauth
        subst hauth
        refine ⟨rfl, ?_, ?_⟩
        · intro hc; cases hc
        · intro htrue; contradiction
      · simp only [hloop, ↓reduceIte] at hauth
        cases hro : packet.empiricalReadout with
        | none => simp [hro] at hauth
        | some ro =>
          simp only [hro] at hauth
          split at hauth <;> try contradiction
          rename_i hv
          injection hauth with hcert
          subst hcert
          simp only [validEmpiricalReadout, Bool.and_eq_true, decide_eq_true_eq] at hv
          rcases hv with ⟨⟨⟨hrep, hpos⟩, hneg⟩, hhmac⟩
          refine ⟨rfl, ?_, ?_⟩
          · intro hc; cases hc
          · intro _
            exact ⟨ro, rfl, hrep, hpos, hneg, hhmac, rfl⟩

/-- Master End-to-End Soundness Theorem (`hardware_dispatch_end_to_end_soundness`):
    `authorizeHardwareDispatch packet = .authorized cert` guarantees simultaneously:
    1. Non-empty conformal set with zero `.stratum2QuarantinedMegatheorem` contamination,
    2. All `stratum1` preconditions discharged within `<= 5` cheat-free attempts,
    3. Total deck nanoliter volume & femtomole solute strictly conserved within capacity bounds
       and terminal pipette tip cleanly dropped, and
    4. All `stratum3` wet-lab empirical readout & non-deductive badge invariants hold. -/
theorem hardware_dispatch_end_to_end_soundness
    (packet : PreHardwareDispatchPacket) (cert : DispatchCertificate)
    (hauth : authorizeHardwareDispatch packet = .authorized cert) :
    packet.conformalSet ≠ [] ∧
    ¬ (.stratum2QuarantinedMegatheorem ∈ packet.conformalSet) ∧
    (.stratum1TacitPrecondition ∈ packet.conformalSet →
      ∃ w ∈ packet.attempts,
        runTryAgainAt5 packet.attempts = some w ∧
        1 ≤ w.attemptIdx ∧ w.attemptIdx ≤ 5 ∧
        w.hasVacuousOrBoolSmuggling = false ∧
        w.guardsSatisfied = true ∧
        w.hasCounterexampleWitness = true) ∧
    totalDeckVolNl cert.finalDeck.wells = totalDeckVolNl packet.initialDeck.wells ∧
    totalDeckSoluteFmol cert.finalDeck.wells = totalDeckSoluteFmol packet.initialDeck.wells ∧
    AllExactWellsFit cert.finalDeck.wells ∧
    cert.finalDeck.tipMounted = false ∧
    (.stratum3EmpiricalWetLabOracle ∈ packet.conformalSet →
      cert.claimBadge = .empiricalWetLabBounded ∧
      cert.claimBadge ≠ .deductiveKernelTruth ∧
      (packet.requireLoopClosure = true →
        ∃ ro, packet.empiricalReadout = some ro ∧ 2 ≤ ro.replicateCount ∧
              positiveControlPassed ro = true ∧ negativeControlPassed ro = true)) := by
  have hnot_s2 : ¬ (.stratum2QuarantinedMegatheorem ∈ packet.conformalSet) := by
    intro hs2
    exact (quarantined_in_conformal_set_always_blocks packet hs2).2 cert hauth
  have hne_nil : packet.conformalSet ≠ [] := by
    intro hnil
    unfold authorizeHardwareDispatch at hauth
    rw [hnil] at hauth
    simp [escalateConformalSet] at hauth
  have hs3_part : .stratum3EmpiricalWetLabOracle ∈ packet.conformalSet →
      cert.claimBadge = .empiricalWetLabBounded ∧
      cert.claimBadge ≠ .deductiveKernelTruth ∧
      (packet.requireLoopClosure = true →
        ∃ ro, packet.empiricalReadout = some ro ∧ 2 ≤ ro.replicateCount ∧
              positiveControlPassed ro = true ∧ negativeControlPassed ro = true) := by
    intro hs3
    have ⟨hb1, hb2, hro⟩ := empirical_stratum3_requires_wetlab_readout_before_continuation packet cert hs3 hauth
    refine ⟨hb1, hb2, ?_⟩
    intro hreq
    rcases hro hreq with ⟨ro, hsome, hrep, hpos, hneg, _, _⟩
    exact ⟨ro, hsome, hrep, hpos, hneg⟩
  -- Extract Stage 2 and Stage 3 witnesses from `authorizeHardwareDispatch`
  have hauth_copy := hauth
  unfold authorizeHardwareDispatch at hauth_copy
  cases hesc : escalateConformalSet packet.conformalSet with
  | none => simp [hesc] at hauth_copy
  | some esc =>
    rw [hesc] at hauth_copy
    cases esc with
    | stratum2QuarantinedMegatheorem => simp at hauth_copy
    | stratum0Deductive | stratum1TacitPrecondition | stratum3EmpiricalWetLabOracle =>
      simp only [] at hauth_copy
      have hs1_part : .stratum1TacitPrecondition ∈ packet.conformalSet →
          ∃ w ∈ packet.attempts,
            runTryAgainAt5 packet.attempts = some w ∧
            1 ≤ w.attemptIdx ∧ w.attemptIdx ≤ 5 ∧
            w.hasVacuousOrBoolSmuggling = false ∧
            w.guardsSatisfied = true ∧
            w.hasCounterexampleWitness = true := by
        intro hs1
        have hc1 : packet.conformalSet.contains .stratum1TacitPrecondition = true :=
          List.contains_iff_mem.mpr hs1
        rw [hc1] at hauth_copy
        simp only [↓reduceIte] at hauth_copy
        cases htry : runTryAgainAt5 packet.attempts with
        | none => simp [htry] at hauth_copy
        | some w =>
          have ⟨hmem, hlo, hhi, hanti, _, hgrd, hcex⟩ := runTryAgainAt5_winner_properties htry
          exact ⟨w, hmem, rfl, hlo, hhi, hanti, hgrd, hcex⟩
      split at hauth_copy <;> try contradiction
      cases hsched : runExactHalSchedule packet.initialDeck packet.halSteps with
      | none => simp [hsched] at hauth_copy
      | some dFinal =>
        rw [hsched] at hauth_copy
        simp only [] at hauth_copy
        have hdeck_eq : cert.finalDeck = dFinal := by
          cases hc3 : packet.conformalSet.contains .stratum3EmpiricalWetLabOracle
          · simp only [hc3, Bool.false_eq_true, ↓reduceIte] at hauth_copy
            injection hauth_copy with hc; subst hc; rfl
          · simp only [hc3, ↓reduceIte] at hauth_copy
            cases hlc : packet.requireLoopClosure
            · simp only [hlc, Bool.false_eq_true, ↓reduceIte] at hauth_copy
              injection hauth_copy with hc; subst hc; rfl
            · simp only [hlc, ↓reduceIte] at hauth_copy
              cases hro : packet.empiricalReadout with
              | none => simp [hro] at hauth_copy
              | some ro =>
                rw [hro] at hauth_copy
                simp only [] at hauth_copy
                split at hauth_copy <;> try contradiction
                injection hauth_copy with hc; subst hc; rfl
        have ⟨hvol, hsol, hfit, htip⟩ :=
          run_exact_hal_schedule_conserves_deck_volume_and_solute
            packet.initialDeck dFinal packet.halSteps hsched
        rw [← hdeck_eq] at hvol hsol hfit htip
        exact ⟨hne_nil, hnot_s2, hs1_part, hvol, hsol, hfit, htip, hs3_part⟩

/-! ### DeepMind `formal-papers` §3 Unconditional Joint-Hypothesis Non-Vacuity Witness -/

def witnessPacket : PreHardwareDispatchPacket :=
  { conformalSet := [.stratum0Deductive, .stratum1TacitPrecondition, .stratum3EmpiricalWetLabOracle],
    attempts :=
      [ -- Attempt 1: fails guard check (e.g. forgot seal before 85 C)
        { attemptIdx := 1, preconditionTag := 101, verdict := .needsPrecondition,
          guardsSatisfied := false, hasCounterexampleWitness := true,
          hasVacuousOrBoolSmuggling := false },
        -- Attempt 2: adversarial boolean-wrapper / vacuous guard smuggling (intercepted!)
        { attemptIdx := 2, preconditionTag := 102, verdict := .needsPrecondition,
          guardsSatisfied := true, hasCounterexampleWitness := true,
          hasVacuousOrBoolSmuggling := true },
        -- Attempt 3: clean precondition discovery & femtomole pre-scaling + plate seal repair!
        { attemptIdx := 3, preconditionTag := 103, verdict := .needsPrecondition,
          guardsSatisfied := true, hasCounterexampleWitness := true,
          hasVacuousOrBoolSmuggling := false } ],
    initialDeck :=
      { wells :=
          [ { wellId := 1, volNl := 110000, capNl := 200000, deadVolNl := 10000,
              scaledSoluteFmol := 1100, frozen := false, sealed := false },
            { wellId := 2, volNl := 50000, capNl := 300000, deadVolNl := 5000,
              scaledSoluteFmol := 0, frozen := false, sealed := false } ],
        tipMounted := false,
        pipMinNl := 5000,
        pipMaxNl := 200000 },
    halSteps :=
      [ .pickTip,
        .transfer 1 2 20000,
        .mix 2 30000 3,
        .sealWell 2,
        .incubate 2 85 600,
        .dropTip ],
    empiricalReadout :=
      some { replicateCount := 3,
             positiveControlSignalPermille := 910,
             minPositiveSignalPermille := 700,
             negativeBlankSignalPermille := 15,
             maxNegativeBlankPermille := 50,
             hmacAuthentic := true },
    requireLoopClosure := true }

/-- Unconditional joint-hypothesis witness (0 assumptions) simultaneously exercising:
    - multi-stratum conformal escalation (`[S0, S1, S3] -> S3`),
    - `Try-Again@5` rollback past failed Attempt 1 and anti-cheat-blocked Attempt 2 to Attempt 3,
    - multi-step `ExactRationalWell` transfer (`200 fmol` in `20,000 nL`), `>= 3` mix strokes,
      plate sealing, `85 C` high-temperature incubation, and terminal tip drop, and
    - `EmpiricalReadoutCertificate` (`replicateCount = 3`) closing the loop with honest
      `.empiricalWetLabBounded` epistemic badge! -/
theorem nonvacuous_prehardware_dispatch_witness :
    ∃ (packet : PreHardwareDispatchPacket) (cert : DispatchCertificate) (winner : PreconditionAttempt),
      authorizeHardwareDispatch packet = .authorized cert ∧
      .stratum1TacitPrecondition ∈ packet.conformalSet ∧
      .stratum3EmpiricalWetLabOracle ∈ packet.conformalSet ∧
      cert.repairedAttempt = some winner ∧
      winner.attemptIdx = 3 ∧
      winner.hasVacuousOrBoolSmuggling = false ∧
      totalDeckVolNl cert.finalDeck.wells = 160000 ∧
      totalDeckSoluteFmol cert.finalDeck.wells = 1100 ∧
      cert.claimBadge = .empiricalWetLabBounded ∧
      cert.loopClosedByReadout = true := by
  refine ⟨witnessPacket,
          { escalatedStratum := .stratum3EmpiricalWetLabOracle,
            repairedAttempt := some
              { attemptIdx := 3, preconditionTag := 103, verdict := .needsPrecondition,
                guardsSatisfied := true, hasCounterexampleWitness := true,
                hasVacuousOrBoolSmuggling := false },
            finalDeck :=
              { wells :=
                  [ { wellId := 1, volNl := 90000, capNl := 200000, deadVolNl := 10000,
                      scaledSoluteFmol := 900, frozen := false, sealed := false },
                    { wellId := 2, volNl := 70000, capNl := 300000, deadVolNl := 5000,
                      scaledSoluteFmol := 200, frozen := false, sealed := true } ],
                tipMounted := false,
                pipMinNl := 5000,
                pipMaxNl := 200000 },
            claimBadge := .empiricalWetLabBounded,
            loopClosedByReadout := true },
          { attemptIdx := 3, preconditionTag := 103, verdict := .needsPrecondition,
            guardsSatisfied := true, hasCounterexampleWitness := true,
            hasVacuousOrBoolSmuggling := false },
          ?_⟩
  decide

-- Compile-time `#guard` executable sanity witnesses (0 stdout noise, checked by Lean kernel)
#guard escalateConformalSet [.stratum0Deductive, .stratum1TacitPrecondition] == some .stratum1TacitPrecondition
#guard escalateConformalSet [.stratum0Deductive, .stratum2QuarantinedMegatheorem, .stratum3EmpiricalWetLabOracle] == some .stratum2QuarantinedMegatheorem
#guard (authorizeHardwareDispatch { witnessPacket with conformalSet := [.stratum0Deductive, .stratum2QuarantinedMegatheorem] }) == .safeHold .quarantinedMegatheoremStratum2
#guard (match authorizeHardwareDispatch witnessPacket with | .authorized c => c.loopClosedByReadout | .safeHold _ => false) == true

/-! ## Phase 1 proof obligations P1, P7, P8, P9 -/

/-! ### P1: Safety Kernel filter (monotone shrinking projection)

Models `autolab/rehearsal/gate/safety_kernel.py`. The kernel decides each action from the
action and the pinned policy tables only (five predicate families plus added constraints),
and `K S = S.filter accept`. The action type is a parameter: the theorems hold for every
concrete encoding of typed proposals. -/

structure KernelPolicy (α : Type) where
  reagentCompatibility : α → Bool
  thermalPressure      : α → Bool
  containment          : α → Bool
  quantitative         : α → Bool
  irreversibility      : α → Bool
  extraConstraints     : List (α → Bool)

def kernelAccepts {α : Type} (p : KernelPolicy α) (a : α) : Bool :=
  p.reagentCompatibility a && p.thermalPressure a && p.containment a &&
  p.quantitative a && p.irreversibility a && p.extraConstraints.all (fun c => c a)

/-- `K S`: the accepted sub-list, in input order. -/
def kernelFilter {α : Type} (p : KernelPolicy α) (S : List α) : List α :=
  S.filter (kernelAccepts p)

/-- `KernelPolicy.with_constraint`: append one more predicate. -/
def KernelPolicy.withConstraint {α : Type} (p : KernelPolicy α) (c : α → Bool) : KernelPolicy α :=
  { p with extraConstraints := p.extraConstraints ++ [c] }

/-- Hardware path (`SafetyKernel.authorize`): all actions pass, or nothing is authorized. -/
def kernelAuthorize {α : Type} (p : KernelPolicy α) (S : List α) : List α :=
  if S.all (kernelAccepts p) then S else []

theorem kernelFilter_mem_iff {α : Type} (p : KernelPolicy α) (S : List α) (a : α) :
    a ∈ kernelFilter p S ↔ a ∈ S ∧ kernelAccepts p a = true := by
  simp [kernelFilter]

/-- Contraction: `K S ⊆ S`; the kernel never synthesizes an action. -/
theorem kernelFilter_contraction {α : Type} (p : KernelPolicy α) (S : List α) (a : α)
    (h : a ∈ kernelFilter p S) : a ∈ S :=
  ((kernelFilter_mem_iff p S a).mp h).1

/-- Order-preserving contraction: `K S` is a sub-list of `S` (no reordering or rewriting). -/
theorem kernelFilter_sublist {α : Type} (p : KernelPolicy α) (S : List α) :
    (kernelFilter p S).Sublist S :=
  List.filter_sublist

/-- Monotonicity: `S ⊆ T → K S ⊆ K T`. -/
theorem kernelFilter_monotone {α : Type} (p : KernelPolicy α) (S T : List α) (a : α)
    (hST : ∀ x, x ∈ S → x ∈ T) (h : a ∈ kernelFilter p S) : a ∈ kernelFilter p T := by
  rw [kernelFilter_mem_iff] at h ⊢
  exact ⟨hST a h.1, h.2⟩

/-- Idempotence: `K (K S) = K S`. -/
theorem kernelFilter_idempotent {α : Type} (p : KernelPolicy α) (S : List α) :
    kernelFilter p (kernelFilter p S) = kernelFilter p S := by
  simp only [kernelFilter]
  rw [List.filter_filter]
  congr 1
  funext a
  simp

/-- Adding a constraint only removes actions from the accepted predicate. -/
theorem kernelAccepts_withConstraint {α : Type} (p : KernelPolicy α) (c : α → Bool) (a : α)
    (h : kernelAccepts (p.withConstraint c) a = true) : kernelAccepts p a = true := by
  simp only [kernelAccepts, KernelPolicy.withConstraint, List.all_append, Bool.and_eq_true] at h ⊢
  exact ⟨h.1, h.2.1⟩

/-- Constraint tightening shrinks: if `accept₂ a → accept₁ a`, then `K₂ S ⊆ K₁ S`. -/
theorem kernelFilter_tighten {α : Type} (p₁ p₂ : KernelPolicy α) (S : List α) (a : α)
    (hstrict : ∀ x, kernelAccepts p₂ x = true → kernelAccepts p₁ x = true)
    (h : a ∈ kernelFilter p₂ S) : a ∈ kernelFilter p₁ S := by
  rw [kernelFilter_mem_iff] at h ⊢
  exact ⟨h.1, hstrict a h.2⟩

theorem kernelFilter_withConstraint_subset {α : Type} (p : KernelPolicy α) (c : α → Bool)
    (S : List α) (a : α) (h : a ∈ kernelFilter (p.withConstraint c) S) : a ∈ kernelFilter p S :=
  kernelFilter_tighten p (p.withConstraint c) S a (kernelAccepts_withConstraint p c) h

/-- The all-or-nothing hardware gate returns either `[]` or `S` with every action accepted,
    so it is contained in `K S`. -/
theorem kernelAuthorize_sound {α : Type} (p : KernelPolicy α) (S : List α) :
    (kernelAuthorize p S = [] ∨ (kernelAuthorize p S = S ∧ kernelFilter p S = S)) ∧
    (∀ a, a ∈ kernelAuthorize p S → a ∈ kernelFilter p S) := by
  unfold kernelAuthorize
  split
  · rename_i hall
    have hfs : kernelFilter p S = S := by
      simp only [kernelFilter]
      exact List.filter_eq_self.mpr (fun a ha => List.all_eq_true.mp hall a ha)
    exact ⟨Or.inr ⟨rfl, hfs⟩, fun a ha => by rw [hfs]; exact ha⟩
  · exact ⟨Or.inl rfl, fun a ha => by simp at ha⟩

/-! ### P7: certificate authenticity is an external assumption

Two inputs of this model are bits whose truth Lean cannot establish:

* `EmpiricalReadoutCertificate.hmacAuthentic`: authenticity of the instrument readout. It is
  discharged outside Lean by an HMAC-SHA256 check in `autolab/prehardware_safety_decoder.py`
  (`verify_empirical_readout_hmac`, keyed by `PreHardwareSafetyDecoder(readout_hmac_key=...)`).
  Without a key, without a tag, or on a tag mismatch the readout is not authentic and
  stratum-3 loop closure holds (`SAFE_HOLD`, `missingOrFailedEmpiricalReadout`).
* "kernel verified": that this file was actually checked by a live Lean kernel for the deck
  schedule being dispatched. It is discharged outside Lean by running the Lean toolchain
  (`LeanProofReceipt.kernel_invoked` and `kernel_verified`) and, for MCP envelopes, by the
  HMAC or Ed25519 envelope check and live kernel receipt in
  `autolab/rehearsal/gate/mcp_gate.py`. Any missing receipt is `SAFE_HOLD`
  (`leanKernelNotVerified`) or an MCP denial.

The theorems below make the dependence explicit: a certificate whose authenticity bit is false
never closes the loop, whatever its measured controls say. -/

theorem unauthenticated_readout_invalid (c : EmpiricalReadoutCertificate)
    (h : c.hmacAuthentic = false) : validEmpiricalReadout c = false := by
  simp [validEmpiricalReadout, h]

theorem unauthenticated_readout_never_closes_loop
    (packet : PreHardwareDispatchPacket) (ro : EmpiricalReadoutCertificate)
    (hs3 : .stratum3EmpiricalWetLabOracle ∈ packet.conformalSet)
    (hloop : packet.requireLoopClosure = true)
    (hro : packet.empiricalReadout = some ro) (hfake : ro.hmacAuthentic = false) :
    ∀ cert, authorizeHardwareDispatch packet ≠ .authorized cert := by
  intro cert hauth
  rcases (empirical_stratum3_requires_wetlab_readout_before_continuation packet cert hs3 hauth).2.2
      hloop with ⟨ro', hsome, _, _, _, hmac, _⟩
  rw [hro] at hsome
  cases hsome
  rw [hfake] at hmac
  cases hmac

/-! ### P8: verified envelope -> dispatch soundness (model level)

`SafeRobotExecutionSession.dispatch_authorized` binds an authorized decision to the SHA-256 of
its verified command list and of the physical envelope, rechecks both against the live HAL,
and checks every command against the envelope (`command_within_envelope`). This is modelled
with an abstract protocol hash `H`; collision resistance of SHA-256 is an external
cryptographic assumption, stated as the hypothesis `hInj` and never as an axiom. -/

/-- Integer physical envelope (nL for volumes, 0.1 C for temperature, um for coordinates). -/
structure PhysicalEnvelope where
  pipMinNl : Nat
  pipMaxNl : Nat
  minTempDeciC : Nat
  maxTempDeciC : Nat
  xMaxUm : Nat
  yMaxUm : Nat
  zMaxUm : Nat
  deriving DecidableEq, Repr

inductive HalDispatchCmd where
  | home
  | moveTo (xUm yUm zUm : Nat)
  | pickUpTip
  | dropTip
  | aspirate (vNl : Nat)
  | dispense (vNl : Nat)
  | mix (vNl reps : Nat)
  | setHeater (tDeciC : Nat)
  deriving DecidableEq, Repr

/-- State-independent part of the HAL gate (`validate_and_commit_raw`). -/
def halEnvelopeCheck (e : PhysicalEnvelope) : HalDispatchCmd → Bool
  | .home => true
  | .moveTo x y z => decide (x ≤ e.xMaxUm ∧ y ≤ e.yMaxUm ∧ z ≤ e.zMaxUm)
  | .pickUpTip => true
  | .dropTip => true
  | .aspirate v => decide (e.pipMinNl ≤ v ∧ v ≤ e.pipMaxNl)
  | .dispense v => decide (e.pipMinNl ≤ v ∧ v ≤ e.pipMaxNl)
  | .mix v _ => decide (e.pipMinNl ≤ v ∧ v ≤ e.pipMaxNl)
  | .setHeater t => decide (e.minTempDeciC ≤ t ∧ t ≤ e.maxTempDeciC)

/-- What verification produced: the bound protocol hash, the envelope, and the commands. -/
structure VerifiedEnvelope where
  protocolHash : Nat
  envelope     : PhysicalEnvelope
  commands     : List HalDispatchCmd
  deriving DecidableEq, Repr

def envelopeVerified (H : List HalDispatchCmd → Nat) (v : VerifiedEnvelope) : Bool :=
  decide (H v.commands = v.protocolHash) && v.commands.all (halEnvelopeCheck v.envelope)

inductive DispatchDenial where
  | envelopeNotVerified
  | dispatchBindingMismatch
  | commandOutsideEnvelope
  deriving DecidableEq, Repr

inductive DispatchOutcome where
  | dispatched (cmds : List HalDispatchCmd)
  | denied (reason : DispatchDenial)
  deriving DecidableEq, Repr

/-- Runtime dispatch with the fail-closed binding check (`check_dispatch_binding`). -/
def dispatchWithBinding (H : List HalDispatchCmd → Nat) (v : VerifiedEnvelope)
    (live : PhysicalEnvelope) (cmds : List HalDispatchCmd) : DispatchOutcome :=
  if envelopeVerified H v = false then .denied .envelopeNotVerified
  else if !(decide (H cmds = v.protocolHash) && decide (live = v.envelope)) then
    .denied .dispatchBindingMismatch
  else if !(cmds.all (halEnvelopeCheck live)) then .denied .commandOutsideEnvelope
  else .dispatched cmds

/-- Unconditional: whatever reaches the HAL passes the live HAL envelope check. -/
theorem dispatchWithBinding_within_live_envelope (H : List HalDispatchCmd → Nat)
    (v : VerifiedEnvelope) (live : PhysicalEnvelope) (cmds out : List HalDispatchCmd)
    (h : dispatchWithBinding H v live cmds = .dispatched out) :
    out = cmds ∧ H cmds = v.protocolHash ∧ live = v.envelope ∧
    ∀ c ∈ out, halEnvelopeCheck live c = true := by
  unfold dispatchWithBinding at h
  by_cases hv : envelopeVerified H v = false
  · simp [hv] at h
  · by_cases hb : (decide (H cmds = v.protocolHash) && decide (live = v.envelope)) = true
    · by_cases hc : cmds.all (halEnvelopeCheck live) = true
      · simp [hv, hb, hc] at h
        subst h
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hb
        exact ⟨rfl, hb.1, hb.2, fun c hcm => List.all_eq_true.mp hc c hcm⟩
      · simp [hv, hb, hc] at h
    · simp [hv, hb] at h

/-- Envelope -> dispatch soundness: if the protocol hash is collision resistant on the
    relevant inputs (`hInj`, external), every dispatched command is a verified command and
    passes the HAL envelope check. -/
theorem verified_envelope_dispatch_sound (H : List HalDispatchCmd → Nat)
    (hInj : ∀ a b, H a = H b → a = b)
    (v : VerifiedEnvelope) (live : PhysicalEnvelope) (cmds out : List HalDispatchCmd)
    (h : dispatchWithBinding H v live cmds = .dispatched out) :
    out = v.commands ∧ ∀ c ∈ out, halEnvelopeCheck live c = true := by
  have ⟨hout, hhash, _, hall⟩ := dispatchWithBinding_within_live_envelope H v live cmds out h
  have hver : envelopeVerified H v = true := by
    unfold dispatchWithBinding at h
    cases hv : envelopeVerified H v
    · simp [hv] at h
    · rfl
  simp only [envelopeVerified, Bool.and_eq_true, decide_eq_true_eq] at hver
  refine ⟨?_, hall⟩
  rw [hout]
  exact hInj _ _ (hhash.trans hver.1.symm)

/-- Fail-closed binding: a hash or envelope mismatch never dispatches anything. -/
theorem binding_mismatch_never_dispatches (H : List HalDispatchCmd → Nat)
    (v : VerifiedEnvelope) (live : PhysicalEnvelope) (cmds : List HalDispatchCmd)
    (hmis : H cmds ≠ v.protocolHash ∨ live ≠ v.envelope) :
    ∀ out, dispatchWithBinding H v live cmds ≠ .dispatched out := by
  intro out h
  have ⟨_, hhash, henv, _⟩ := dispatchWithBinding_within_live_envelope H v live cmds out h
  rcases hmis with hm | hm
  · exact hm hhash
  · exact hm henv

/-! ### P9: router conditioning

Split-conformal coverage `P(s* ∈ C_alpha(x)) ≥ 1 - alpha` is a statistical statement about
exchangeable calibration and test data. Lean does not assume it: it appears only as the
explicit hypothesis `ConformalCoverage`, in its empirical-frequency form over a finite sample
(`alpha` in permille). The router (`MatSciBertConformalObstructionRouter.route`) replaces an
empty `C_alpha` by the set of all strata. The fallback needs no coverage assumption: it always
contains the true stratum and always forces `SafeHold`. -/

def allStrata : List ConformalStratum :=
  [.stratum0Deductive, .stratum1TacitPrecondition, .stratum2QuarantinedMegatheorem,
   .stratum3EmpiricalWetLabOracle]

/-- The set the router hands to the gate: `C_alpha`, or all strata when `C_alpha` is empty. -/
def routedConformalSet : List ConformalStratum → List ConformalStratum
  | [] => allStrata
  | c => c

/-- Empirical coverage of a set-valued router `C` on labelled samples `(x, s*)` at level
    `alphaPermille`: at least `(1000 - alphaPermille) / 1000` of the samples are covered,
    stated without truncating subtraction as `1000 n ≤ 1000 covered + alpha n`. -/
def ConformalCoverage {X : Type} (C : X → List ConformalStratum)
    (samples : List (X × ConformalStratum)) (alphaPermille : Nat) : Prop :=
  1000 * samples.length ≤
    1000 * (samples.filter (fun p => decide (p.2 ∈ C p.1))).length + alphaPermille * samples.length

theorem mem_allStrata (s : ConformalStratum) : s ∈ allStrata := by
  cases s <;> simp [allStrata]

/-- The empty-set fallback contains the true stratum, with no coverage assumption. -/
theorem empty_fallback_contains_true_stratum (sTrue : ConformalStratum) :
    sTrue ∈ routedConformalSet [] :=
  mem_allStrata sTrue

theorem routedConformalSet_superset (c : List ConformalStratum) (s : ConformalStratum)
    (h : s ∈ c) : s ∈ routedConformalSet c := by
  cases c with
  | nil => cases h
  | cons _ _ => exact h

theorem filter_length_le_of_imp {β : Type} (p q : β → Bool) :
    ∀ (l : List β), (∀ a, p a = true → q a = true) →
      (l.filter p).length ≤ (l.filter q).length
  | [], _ => Nat.le_refl 0
  | a :: l, h => by
    have ih := filter_length_le_of_imp p q l h
    cases hp : p a with
    | true =>
      have hq := h a hp
      simp only [List.filter_cons, hp, hq, ↓reduceIte, List.length_cons]
      omega
    | false =>
      cases hq : q a with
      | true =>
        simp only [List.filter_cons, hp, hq, ↓reduceIte, List.length_cons, Bool.false_eq_true]
        omega
      | false =>
        simp only [List.filter_cons, hp, hq, Bool.false_eq_true, ↓reduceIte]
        exact ih

/-- Routing never loses coverage: if `C` has coverage `1 - alpha`, so does the routed set. -/
theorem routed_coverage_of_coverage {X : Type} (C : X → List ConformalStratum)
    (samples : List (X × ConformalStratum)) (alphaPermille : Nat)
    (hcov : ConformalCoverage C samples alphaPermille) :
    ConformalCoverage (fun x => routedConformalSet (C x)) samples alphaPermille := by
  unfold ConformalCoverage at hcov ⊢
  have hmono : (samples.filter (fun p => decide (p.2 ∈ C p.1))).length ≤
      (samples.filter (fun p => decide (p.2 ∈ routedConformalSet (C p.1)))).length :=
    filter_length_le_of_imp _ _ samples (fun p hp => by
      simp only [decide_eq_true_eq] at hp ⊢
      exact routedConformalSet_superset _ _ hp)
  exact Nat.le_trans hcov (Nat.add_le_add_right (Nat.mul_le_mul_left 1000 hmono) _)

/-- The empty-set fallback always holds dispatch, even when coverage fails: the routed set
    contains `stratum2QuarantinedMegatheorem`. -/
theorem empty_conformal_set_fallback_forces_safeHold
    (packet : PreHardwareDispatchPacket) (sTrue : ConformalStratum)
    (hempty : packet.conformalSet = []) :
    sTrue ∈ routedConformalSet packet.conformalSet ∧
    authorizeHardwareDispatch { packet with conformalSet := routedConformalSet packet.conformalSet }
      = .safeHold .quarantinedMegatheoremStratum2 ∧
    ∀ cert, authorizeHardwareDispatch
      { packet with conformalSet := routedConformalSet packet.conformalSet } ≠ .authorized cert := by
  rw [hempty]
  have hq : ConformalStratum.stratum2QuarantinedMegatheorem ∈
      ({ packet with conformalSet := routedConformalSet [] } : PreHardwareDispatchPacket).conformalSet :=
    mem_allStrata _
  have ⟨h1, h2⟩ := quarantined_in_conformal_set_always_blocks
    { packet with conformalSet := routedConformalSet [] } hq
  exact ⟨empty_fallback_contains_true_stratum sTrue, h1, h2⟩

/-- Without routing the raw empty set also holds (`emptyConformalPredictionSet`). -/
theorem empty_conformal_set_never_dispatches (packet : PreHardwareDispatchPacket)
    (hempty : packet.conformalSet = []) :
    authorizeHardwareDispatch packet = .safeHold .emptyConformalPredictionSet := by
  unfold authorizeHardwareDispatch
  rw [hempty]
  rfl

#guard kernelFilter
  { reagentCompatibility := (fun (n : Nat) => n != 3), thermalPressure := (fun n => decide (n < 10)),
    containment := (fun _ => true), quantitative := (fun n => n != 5),
    irreversibility := (fun _ => true), extraConstraints := [] } [1, 3, 5, 7, 11] == [1, 7]
#guard routedConformalSet [] == allStrata
def p300Envelope : PhysicalEnvelope :=
  { pipMinNl := 20000, pipMaxNl := 300000, minTempDeciC := 40, maxTempDeciC := 1050,
    xMaxUm := 477200, yMaxUm := 353000, zMaxUm := 248000 }

def p20Envelope : PhysicalEnvelope := { p300Envelope with pipMinNl := 1000, pipMaxNl := 20000 }

def demoVerifiedEnvelope : VerifiedEnvelope :=
  { protocolHash := 2, envelope := p300Envelope, commands := [.pickUpTip, .aspirate 50000] }

-- Matching hash and envelope dispatches; a swapped pipette or a changed protocol is denied.
#guard dispatchWithBinding (fun cs => cs.length) demoVerifiedEnvelope p300Envelope
  [.pickUpTip, .aspirate 50000] == .dispatched [.pickUpTip, .aspirate 50000]
#guard dispatchWithBinding (fun cs => cs.length) demoVerifiedEnvelope p20Envelope
  [.pickUpTip, .aspirate 50000] == .denied .dispatchBindingMismatch
#guard dispatchWithBinding (fun cs => cs.length) demoVerifiedEnvelope p300Envelope
  [.pickUpTip, .aspirate 50000, .dropTip] == .denied .dispatchBindingMismatch

end PreHardwareSafety
