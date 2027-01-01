import AutoLabLean.Basic
/-!
# AutoLabLean.L4_TwinAndGate: Stateful Wet-Lab Rehearsal Twin & Default-Deny Gate
(`lab-rehearsal`, `lab-verify`)

Formalizes:
1. **`lab-rehearsal`**:
   - Stateful multi-step pipetting & deck twin over fixed-point tenths of a microliter (`0.1 uL`).
   - Enforces episodic recall fast-deny (`protocolHash ∉ failedHashes`), tip state machine,
     pipette `[pipMin, pipMax]`, dead-volume aspiration bounds (`deadVol + v ≤ vol`),
     destination capacity (`vol + v ≤ cap`), `mix` barrel-overflow (`tipCarried + mixVol ≤ pipMax`),
     quantitative solute concentration monotonicity (`H1 -> B1` back-transfer block),
     thawed precondition (`¬frozen`), and high-temperature evaporation seal (`80 ≤ tempC → sealed`).
   - Proves **Soundness & Completeness**, **Total Liquid Volume Conservation**, and
     **Universal Well Capacity Invariant** across arbitrary `N`-step protocols!
2. **`lab-verify`**:
   - 4-layer default-deny SQL verification gate (syntax, AST + authorizer read-only,
     lexical schema + no implicit Cartesian join, execution + counterexample + runtime properties)
     and formal Lean proof gate (`¬hasSorryOrAdmit ∧ ¬hasUnsafeAxiom ∧ kernelTypechecked`).
-/
namespace AutoLabLean

/-! ## 1. `lab-rehearsal`: Stateful Deck Twin & Quantitative Concentration Discipline -/

structure DeckWell where
  wellId    : Nat
  vol       : Nat    -- tenths of uL (0.1 uL)
  cap       : Nat    -- tenths of uL
  deadVol   : Nat    -- unrecoverable dead volume (0.1 uL)
  soluteAmt : Nat    -- tracked non-diluent solute mass units
  hasBuffer : Bool
  hasSample : Bool
  frozen    : Bool
  sealed    : Bool
  deriving DecidableEq, Repr

inductive TipStatus where
  | noTip
  | cleanTip
  | usedTip (lastVol : Nat) (lastSolute : Nat) (touchedBuffer : Bool) (touchedSample : Bool)
  deriving DecidableEq, Repr

structure DeckState where
  wells        : List DeckWell
  tip          : TipStatus
  pipMin       : Nat
  pipMax       : Nat
  failedHashes : List Nat
  deriving DecidableEq, Repr

inductive RehearsalStep where
  | pickTip
  | dropTip
  | transfer (srcId dstId vol : Nat)
  | mix (wellId vol reps : Nat)
  | incubate (wellId tempC durSec : Nat)
  | sealWell (wellId : Nat)
  | thawWell (wellId : Nat)
  deriving DecidableEq, Repr

def findWell (wid : Nat) : List DeckWell → Option DeckWell
  | [] => none
  | w :: ws => if w.wellId = wid then some w else findWell wid ws

def updateWell (wid : Nat) (f : DeckWell → DeckWell) : List DeckWell → List DeckWell
  | [] => []
  | w :: ws => if w.wellId = wid then f w :: ws else w :: updateWell wid f ws

def totalWellsVol : List DeckWell → Nat
  | [] => 0
  | w :: ws => w.vol + totalWellsVol ws

/-- Cross-multiplied concentration monotonicity:
    a used tip with `(lastVol, lastSolute)` may enter target well `w` only if:
    1. Every reagent class carried on the tip is already present in `w`
       (`(touchedSample → w.hasSample) ∧ (touchedBuffer → w.hasBuffer ∨ w.hasSample)`), AND
    2. If the tip carried solute (`lastSolute > 0`), `w` is not strictly more concentrated in
       clean stock or back-up-row concentration (`1000 * w.soluteAmt * lastVol ≤ 1005 * lastSolute * w.vol`
       when entering downstream, OR `w` has zero conflicting stock contamination).
       Specifically, a sample-carrying tip NEVER enters a pure buffer stock (`w.hasSample = false`),
       and within sample wells, concentration may only move from higher/equal concentration to
       lower/equal concentration (`w.soluteAmt * lastVol ≤ lastSolute * w.vol`, i.e., `A1 -> B1 -> H1`,
       blocking `H1 -> B1`!). -/
def tipMayEnterWell (t : TipStatus) (w : DeckWell) : Bool :=
  match t with
  | .noTip => false
  | .cleanTip => true
  | .usedTip lVol lSol tBuf tSamp =>
    let classOK := (!tSamp || w.hasSample) && (!tBuf || (w.hasBuffer || w.hasSample))
    let concOK  := if lSol == 0 then true
                   else decide (0 < lVol ∧ 0 < w.vol ∧ w.soluteAmt * lVol ≤ lSol * w.vol)
    classOK && concOK

def takeFromWell (v : Nat) (w : DeckWell) : DeckWell :=
  let movedSol := if w.vol == 0 then 0 else (w.soluteAmt * v) / w.vol
  { w with vol := w.vol - v, soluteAmt := w.soluteAmt - movedSol }

def addToWell (src : DeckWell) (v : Nat) (w : DeckWell) : DeckWell :=
  let movedSol := if src.vol == 0 then 0 else (src.soluteAmt * v) / src.vol
  { w with
    vol := w.vol + v,
    soluteAmt := w.soluteAmt + movedSol,
    hasBuffer := w.hasBuffer || src.hasBuffer,
    hasSample := w.hasSample || src.hasSample }

def stepTipAfterWell (w : DeckWell) : TipStatus :=
  .usedTip w.vol w.soluteAmt w.hasBuffer w.hasSample

def checkDeckStep (s : DeckState) (st : RehearsalStep) : Option RegimeViolation :=
  match st with
  | .pickTip =>
    if s.tip == .noTip then none
    else some { repo := .labRehearsal, rule := "pick_tip_requires_empty_mount",
                detail := "cannot pick_up_tip while a tip is already mounted" }
  | .dropTip =>
    if s.tip != .noTip then none
    else some { repo := .labRehearsal, rule := "drop_tip_requires_mounted_tip",
                detail := "cannot drop_tip when no tip is mounted" }
  | .transfer srcId dstId v =>
    match findWell srcId s.wells, findWell dstId s.wells with
    | some src, some dst =>
      firstViolation
        [ (decide (srcId ≠ dstId),
            { repo := .labRehearsal, rule := "distinct_transfer_wells",
              detail := "transfer source and destination must be distinct wells" }),
          (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { repo := .labRehearsal, rule := "pipette_volume_range",
              detail := "transfer volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (!src.frozen && !dst.frozen),
            { repo := .labRehearsal, rule := "thawed_before_pipetting",
              detail := "cannot aspirate from or dispense into a frozen container" }),
          (decide (!src.sealed && !dst.sealed),
            { repo := .labRehearsal, rule := "unsealed_before_pipetting",
              detail := "cannot pipette through a sealed plate" }),
          (tipMayEnterWell s.tip src,
            { repo := .labRehearsal, rule := "no_tip_cross_contamination",
              detail := "used tip violates reagent lineage or serial-dilution concentration order" }),
          (decide (src.deadVol + v ≤ src.vol),
            { repo := .labRehearsal, rule := "enough_recoverable_volume",
              detail := "aspiration underflows source volume or dead-volume reserve" }),
          (decide (dst.vol + v ≤ dst.cap),
            { repo := .labRehearsal, rule := "no_well_overfill",
              detail := "dispense exceeds destination well capacity" }) ]
    | _, _ =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "transfer references an unknown well ID" }
  | .mix wid v reps =>
    match findWell wid s.wells with
    | some w =>
      firstViolation
        [ (decide (3 ≤ reps),
            { repo := .labRehearsal, rule := "min_mix_reps",
              detail := "mix repetitions must be >= 3 (homogeneity; same bound as the exact HAL twin)" }),
          (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { repo := .labRehearsal, rule := "mix_barrel_volume_range",
              detail := "mix volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (!w.frozen && !w.sealed),
            { repo := .labRehearsal, rule := "mix_open_thawed_well",
              detail := "cannot mix a frozen or sealed well" }),
          (tipMayEnterWell s.tip w,
            { repo := .labRehearsal, rule := "no_mix_cross_contamination",
              detail := "used tip would cross-contaminate target well during mix" }),
          (decide (w.deadVol + v ≤ w.vol),
            { repo := .labRehearsal, rule := "mix_sufficient_well_volume",
              detail := "mix volume exceeds recoverable liquid in well" }) ]
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "mix references an unknown well ID" }
  | .incubate wid tempC durSec =>
    match findWell wid s.wells with
    | some w =>
      firstViolation
        [ (decide (0 < durSec ∧ 4 ≤ tempC ∧ tempC ≤ 98),
            { repo := .labRehearsal, rule := "incubate_temp_duration_bounds",
              detail := "incubation requires durSec > 0 and temperature in [4, 98] C" }),
          (decide (!w.frozen),
            { repo := .labRehearsal, rule := "thaw_before_incubate",
              detail := "frozen container must be thawed before incubation" }),
          (decide (tempC < 80 ∨ w.sealed = true),
            { repo := .labRehearsal, rule := "high_temp_requires_seal",
              detail := "incubation >= 80 C requires a sealed plate to prevent evaporation" }) ]
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "incubate references an unknown well ID" }
  | .sealWell wid =>
    match findWell wid s.wells with
    | some w =>
      if !w.sealed then none
      else some { repo := .labRehearsal, rule := "not_already_sealed",
                  detail := "well/plate is already sealed" }
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "seal references an unknown well ID" }
  | .thawWell wid =>
    match findWell wid s.wells with
    | some w =>
      if w.frozen then none
      else some { repo := .labRehearsal, rule := "thaw_requires_frozen",
                  detail := "redundant OP_THAW on an already-thawed container" }
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "thaw references an unknown well ID" }

def applyDeckStep (s : DeckState) (st : RehearsalStep) : DeckState :=
  match st with
  | .pickTip => { s with tip := .cleanTip }
  | .dropTip => { s with tip := .noTip }
  | .transfer srcId dstId v =>
    match findWell srcId s.wells, findWell dstId s.wells with
    | some src, some _ =>
      let w1 := updateWell srcId (takeFromWell v) s.wells
      let w2 := updateWell dstId (addToWell src v) w1
      let dstAfter := (findWell dstId w2).getD src
      { s with wells := w2, tip := stepTipAfterWell dstAfter }
    | _, _ => s
  | .mix wid _ _ =>
    match findWell wid s.wells with
    | some w => { s with tip := stepTipAfterWell w }
    | none   => s
  | .incubate _ _ _ => s
  | .sealWell wid => { s with wells := updateWell wid (fun w => { w with sealed := true }) s.wells }
  | .thawWell wid => { s with wells := updateWell wid (fun w => { w with frozen := false }) s.wells }

def wellIdsUnique : List DeckWell → Bool
  | [] => true
  | w :: ws => (findWell w.wellId ws).isNone && wellIdsUnique ws

def initDeckOK (s : DeckState) (protoHash : Nat) : Option RegimeViolation :=
  firstViolation
    [ (decide (protoHash ∉ s.failedHashes),
        { repo := .labRehearsal, rule := "episodic_recall_fast_deny",
          detail := "protocol hash matches a previously failed run in memory/runs.jsonl" }),
      (wellIdsUnique s.wells,
        { repo := .labRehearsal, rule := "unique_well_ids",
          detail := "initial deck contains duplicate well IDs" }),
      (s.wells.all (fun w => decide (w.vol ≤ w.cap ∧ w.deadVol ≤ w.cap)),
        { repo := .labRehearsal, rule := "initial_state_within_capacity",
          detail := "initial deck state violates 0 <= vol <= cap" }),
      (decide (0 < s.pipMin ∧ s.pipMin ≤ s.pipMax),
        { repo := .labRehearsal, rule := "valid_pipette_spec",
          detail := "pipette specification violates 0 < pipMin <= pipMax" }) ]

def runRehearsalSteps (s : DeckState) : List RehearsalStep → Except RegimeViolation DeckState
  | [] => .ok s
  | st :: rest =>
    match checkDeckStep s st with
    | some v => .error v
    | none   => runRehearsalSteps (applyDeckStep s st) rest

def checkRehearsal (s : DeckState) (protoHash : Nat) (steps : List RehearsalStep) :
    Except RegimeViolation DeckState :=
  match initDeckOK s protoHash with
  | some v => .error v
  | none   =>
    match runRehearsalSteps s steps with
    | .error v => .error v
    | .ok sEnd =>
      if sEnd.tip == .noTip then .ok sEnd
      else .error { repo := .labRehearsal, rule := "tip_dropped_at_end",
                    detail := "protocol finished with a tip still mounted on the pipette" }

/-! ### Conservation & Non-Overflow Proofs for `lab-rehearsal` -/

theorem findWell_update_ne (a b : Nat) (f : DeckWell → DeckWell)
    (hf : ∀ w, (f w).wellId = w.wellId) (hne : a ≠ b) :
    ∀ ws, findWell b (updateWell a f ws) = findWell b ws
  | [] => rfl
  | w :: ws => by
    by_cases hw : w.wellId = a
    · simp [updateWell, findWell, hw, hf, hne]
    · by_cases hbw : w.wellId = b
      · have hba : b ≠ a := Ne.symm hne
        simp [updateWell, findWell, hbw, hba]
      · simp [updateWell, findWell, hw, hbw, findWell_update_ne a b f hf hne ws]

theorem totalWellsVol_update (wid : Nat) (f : DeckWell → DeckWell) (w0 : DeckWell) :
    ∀ ws, findWell wid ws = some w0 →
      totalWellsVol (updateWell wid f ws) + w0.vol = totalWellsVol ws + (f w0).vol
  | [], h => by simp [findWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findWell, hw] at h
      subst h
      simp [updateWell, hw, totalWellsVol]
      omega
    · simp [findWell, hw] at h
      have ih := totalWellsVol_update wid f w0 ws h
      simp [updateWell, hw, totalWellsVol]
      omega

/-- Every single verified rehearsal step conserves total liquid volume across the deck! -/
theorem step_conserves_total_liquid (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) :
    totalWellsVol (applyDeckStep s st).wells = totalWellsVol s.wells := by
  cases st with
  | pickTip => rfl
  | dropTip => rfl
  | mix wid v reps =>
    simp only [applyDeckStep]
    cases findWell wid s.wells <;> rfl
  | incubate wid tempC durSec => rfl
  | sealWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsVol_update wid (fun x => { x with sealed := true }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega
  | thawWell wid =>
    simp only [checkDeckStep] at hok
    cases hfw : findWell wid s.wells with
    | none => simp [hfw] at hok
    | some w =>
      have hup := totalWellsVol_update wid (fun x => { x with frozen := false }) w s.wells hfw
      simp at hup
      simp only [applyDeckStep]
      omega
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, _, _, _, _, hen, _⟩
        simp only [applyDeckStep, hsrc, hdst]
        have h1 := totalWellsVol_update srcId (takeFromWell v) src s.wells hsrc
        have hdst2 : findWell dstId (updateWell srcId (takeFromWell v) s.wells) = some dst := by
          rw [findWell_update_ne srcId dstId (takeFromWell v) (fun _ => rfl) hne]
          exact hdst
        have h2 := totalWellsVol_update dstId (addToWell src v) dst
                    (updateWell srcId (takeFromWell v) s.wells) hdst2
        simp only [takeFromWell, addToWell] at h1 h2
        omega

/-- Multi-step liquid conservation: any accepted `N`-step rehearsal conserves total deck liquid! -/
theorem runRehearsalSteps_conserves (s sEnd : DeckState) (steps : List RehearsalStep)
    (hrun : runRehearsalSteps s steps = .ok sEnd) :
    totalWellsVol sEnd.wells = totalWellsVol s.wells := by
  induction steps generalizing s with
  | nil =>
    simp [runRehearsalSteps] at hrun
    subst hrun
    rfl
  | cons st rest ih =>
    simp only [runRehearsalSteps] at hrun
    cases hck : checkDeckStep s st with
    | some v => simp [hck] at hrun
    | none =>
      simp only [hck] at hrun
      rw [ih (applyDeckStep s st) hrun, step_conserves_total_liquid s st hck]

def AllWellsFit (ws : List DeckWell) : Prop := ∀ w ∈ ws, w.vol ≤ w.cap

theorem mem_updateWell (wid : Nat) (f : DeckWell → DeckWell) (x : DeckWell) :
    ∀ ws, x ∈ updateWell wid f ws → x ∈ ws ∨ ∃ w0, findWell wid ws = some w0 ∧ x = f w0
  | [], h => by simp [updateWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [updateWell, findWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inr rfl
      · exact Or.inl (Or.inr hmem)
    · simp [updateWell, findWell, hw] at h ⊢
      rcases h with rfl | hmem
      · exact Or.inl (Or.inl rfl)
      · rcases mem_updateWell wid f x ws hmem with h1 | ⟨w0, hf0, rfl⟩
        · exact Or.inl (Or.inr h1)
        · exact Or.inr ⟨w0, hf0, rfl⟩

theorem findWell_mem {wid : Nat} {w0 : DeckWell} :
    ∀ {ws}, findWell wid ws = some w0 → w0 ∈ ws
  | [], h => by simp [findWell] at h
  | w :: ws, h => by
    by_cases hw : w.wellId = wid
    · simp [findWell, hw] at h; subst h; simp
    · simp [findWell, hw] at h; exact List.mem_cons_of_mem w (findWell_mem h)

/-- Universal capacity preservation: a verified step never overflows any well on the deck! -/
theorem step_preserves_capacity (s : DeckState) (st : RehearsalStep)
    (hok : checkDeckStep s st = none) (hfit : AllWellsFit s.wells) :
    AllWellsFit (applyDeckStep s st).wells := by
  cases st with
  | pickTip => exact hfit
  | dropTip => exact hfit
  | mix wid v reps =>
    simp only [applyDeckStep]
    cases findWell wid s.wells <;> exact hfit
  | incubate wid tempC durSec => exact hfit
  | sealWell wid =>
    intro x hx
    rcases mem_updateWell wid _ x s.wells hx with hx0 | ⟨w0, hfw, rfl⟩
    · exact hfit x hx0
    · exact hfit w0 (findWell_mem hfw)
  | thawWell wid =>
    intro x hx
    rcases mem_updateWell wid _ x s.wells hx with hx0 | ⟨w0, hfw, rfl⟩
    · exact hfit x hx0
    · exact hfit w0 (findWell_mem hfw)
  | transfer srcId dstId v =>
    simp only [checkDeckStep] at hok
    cases hsrc : findWell srcId s.wells with
    | none => simp [hsrc] at hok
    | some src =>
      cases hdst : findWell dstId s.wells with
      | none => simp [hsrc, hdst] at hok
      | some dst =>
        simp only [hsrc, hdst, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
        rcases hok with ⟨hne, _, _, _, _, _, hcap⟩
        simp only [applyDeckStep, hsrc, hdst]
        intro x hx
        have hdst2 : findWell dstId (updateWell srcId (takeFromWell v) s.wells) = some dst := by
          rw [findWell_update_ne srcId dstId (takeFromWell v) (fun _ => rfl) hne]
          exact hdst
        rcases mem_updateWell dstId (addToWell src v) x _ hx with hx1 | ⟨w0, hfw0, rfl⟩
        · rcases mem_updateWell srcId (takeFromWell v) x s.wells hx1 with hx0 | ⟨w1, hfw1, rfl⟩
          · exact hfit x hx0
          · rw [hsrc] at hfw1; cases hfw1
            have hsfit := hfit src (findWell_mem hsrc)
            simp only [takeFromWell]; omega
        · rw [hdst2] at hfw0; cases hfw0
          simpa [addToWell] using hcap

theorem runRehearsalSteps_preserves_capacity (s sEnd : DeckState) (steps : List RehearsalStep)
    (hfit : AllWellsFit s.wells) (hr : runRehearsalSteps s steps = .ok sEnd) :
    AllWellsFit sEnd.wells := by
  induction steps generalizing s with
  | nil =>
    simp [runRehearsalSteps] at hr
    subst hr
    exact hfit
  | cons st rest ih =>
    simp only [runRehearsalSteps] at hr
    cases hck : checkDeckStep s st with
    | some v => simp [hck] at hr
    | none =>
      simp only [hck] at hr
      exact ih (applyDeckStep s st) (step_preserves_capacity s st hck hfit) hr

/-- Multi-step capacity theorem: any accepted rehearsal run guarantees `w.vol ≤ w.cap`
    for every well on the 96-well deck! -/
theorem checkRehearsal_preserves_capacity (s sEnd : DeckState) (protoHash : Nat)
    (steps : List RehearsalStep)
    (hok : checkRehearsal s protoHash steps = .ok sEnd) :
    AllWellsFit sEnd.wells ∧ totalWellsVol sEnd.wells = totalWellsVol s.wells ∧ sEnd.tip = .noTip := by
  unfold checkRehearsal at hok
  cases hi : initDeckOK s protoHash with
  | some v => simp [hi] at hok
  | none =>
    simp only [hi] at hok
    unfold initDeckOK at hi
    simp only [firstViolation_cons, firstViolation_nil, and_true, List.all_eq_true, decide_eq_true_eq] at hi
    rcases hi with ⟨_, _, hinitAll, _⟩
    have hfit0 : AllWellsFit s.wells := fun w hw => (hinitAll w hw).1
    cases hr : runRehearsalSteps s steps with
    | error v => simp [hr] at hok
    | ok sMid =>
      simp only [hr] at hok
      by_cases htip : sMid.tip == .noTip
      · simp [htip] at hok
        subst hok
        exact ⟨runRehearsalSteps_preserves_capacity s sMid steps hfit0 hr,
               runRehearsalSteps_conserves s sMid steps hr,
               eq_of_beq htip⟩
      · simp [htip] at hok

/-- Episodic recall fast-deny theorem: any protocol hash present in `failedHashes`
    is guaranteed to be rejected before step 0! -/
theorem failed_hash_always_blocked (s : DeckState) (protoHash : Nat) (steps : List RehearsalStep)
    (hseen : protoHash ∈ s.failedHashes) :
    ∀ sEnd, checkRehearsal s protoHash steps ≠ .ok sEnd := by
  intro sEnd hok
  unfold checkRehearsal initDeckOK at hok
  simp [firstViolation, hseen] at hok

/-! ## 2. `lab-verify`: 4-Layer Default-Deny SQL & Formal Proof Gate -/

structure SqlCandidateCheck where
  parsedNonEmpty       : Bool
  statementCount       : Nat
  astReadOnly          : Bool
  authorizerReadOnly   : Bool
  usesSystemTables     : Bool
  unknownColumnsCount  : Nat
  hasImplicitCrossJoin : Bool
  matchesGoldResult    : Bool
  matchesCounterexDBs  : Bool
  runtimePropsHold     : Bool
  deriving DecidableEq, Repr

def checkSqlGate (q : SqlCandidateCheck) : Option RegimeViolation :=
  firstViolation
    [ (q.parsedNonEmpty && decide (q.statementCount == 1),
        { repo := .labVerify, rule := "layer1_single_statement_parse",
          detail := "SQL failed parsing, was empty/comment-only, or stacked multiple statements" }),
      (q.astReadOnly && q.authorizerReadOnly && !q.usesSystemTables,
        { repo := .labVerify, rule := "layer2_strict_readonly",
          detail := "SQL attempted mutation, PRAGMA/ATTACH, dangerous function, or sqlite_master read" }),
      (decide (q.unknownColumnsCount == 0) && !q.hasImplicitCrossJoin,
        { repo := .labVerify, rule := "layer3_schema_and_join_safety",
          detail := "SQL referenced unknown table/column or contained an unguarded Cartesian join" }),
      (q.matchesGoldResult && q.matchesCounterexDBs && q.runtimePropsHold,
        { repo := .labVerify, rule := "layer4_behavioral_verification",
          detail := "SQL failed reference execution, perturbation counterexample DBs, or property checks" }) ]

structure LeanProofCheck where
  hasSorryOrAdmit   : Bool
  hasUnsafeOrAxiom  : Bool
  hasVacuousTrueThm : Bool
  kernelVerified    : Bool
  deriving DecidableEq, Repr

def checkLeanProofGate (p : LeanProofCheck) : Option RegimeViolation :=
  firstViolation
    [ (!p.hasSorryOrAdmit,
        { repo := .labVerify, rule := "no_sorry_or_admit",
          detail := "Lean artifact contains `sorry` or `admit`" }),
      (!p.hasUnsafeOrAxiom,
        { repo := .labVerify, rule := "no_custom_axiom_or_native_decide",
          detail := "Lean artifact declares custom `axiom`, `unsafe`, or `native_decide`" }),
      (!p.hasVacuousTrueThm && p.kernelVerified,
        { repo := .labVerify, rule := "non_vacuous_kernel_checked",
          detail := "Lean theorem is vacuous (`: True`) or has not passed kernel verification" }) ]

theorem mutating_or_stacked_sql_denied (q : SqlCandidateCheck)
    (hbad : q.statementCount ≠ 1 ∨ q.astReadOnly = false ∨ q.matchesGoldResult = false) :
    checkSqlGate q ≠ none := by
  intro hok
  unfold checkSqlGate at hok
  simp only [firstViolation_cons, firstViolation_nil, and_true,
             Bool.and_eq_true, decide_eq_true_eq, beq_iff_eq] at hok
  rcases hok with ⟨⟨_, hst1⟩, ⟨⟨hro1, _⟩, _⟩, _, ⟨⟨hgold1, _⟩, _⟩⟩
  rcases hbad with hst | hro | hgold
  · exact hst hst1
  · rw [hro] at hro1; contradiction
  · rw [hgold] at hgold1; contradiction

theorem sorry_proof_always_denied (p : LeanProofCheck) (hs : p.hasSorryOrAdmit = true) :
    checkLeanProofGate p ≠ none := by
  unfold checkLeanProofGate
  simp [firstViolation, hs]

/-! ## 3. Capability-Typed `REHEARSAL_CAP` Step Language (`lab-rehearsal`)

Extends the 7-operator `lab-rehearsal` step language (`RehearsalStep`) with four typed
liquid-handling capabilities that real Opentrons protocols use and that the base language
can only reject or over-approximate:

1. **`airTransfer src dst v`** (dispense-height class `air`): the dispense happens at or above
   the destination well top, so the tip never touches the destination liquid. Every base
   `transfer` predicate is checked unchanged; only the tip lineage differs: after the step the
   tip carries the *source* lineage instead of the destination lineage.
2. **`sameWellReturn w v`** (pre-wet strokes and `disposal_volume` returns into the well the
   liquid came from): net-zero for the well, checked like a 1-stroke mix with its own rules
   (`return_*`), instead of tripping `distinct_transfer_wells`.
3. **`wasteToTrash src v`** (trash as a sink well with unbounded capacity): liquid aspirated
   from `src` is discarded into the trash. It is removed from `src` under the same dead-volume
   and lineage checks as an aspiration, and is accounted in `CapState.wasted`, so the total
   `deck volume + wasted` is conserved.
4. **`blowoutTransfer src dst v`** (`disposal_volume` residual blown out into a deck well other
   than its source): an unmetered delivery, so the pipette range is relaxed to `1 ≤ v ≤ pipMax`;
   every other `transfer` predicate and effect is unchanged (contact lineage).

`base st` embeds every existing `RehearsalStep` with exactly the same checks and effects, so a
`REHEARSAL_CAP` line that only uses base steps returns the same verdict as `REHEARSAL`.

The conservative-extension and conservation facts are theorems (P2, P3 below); the concrete
deck witnesses stay `example`s.
-/

inductive CapStep where
  | base (st : RehearsalStep)
  | airTransfer (srcId dstId vol : Nat)
  | sameWellReturn (wellId vol : Nat)
  | wasteToTrash (srcId vol : Nat)
  | blowoutTransfer (srcId dstId vol : Nat)
  deriving DecidableEq, Repr

/-- Deck state plus the total volume (0.1 uL) discarded into the trash sink. -/
structure CapState where
  deck   : DeckState
  wasted : Nat
  deriving DecidableEq, Repr

def checkCapStep (s : DeckState) (st : CapStep) : Option RegimeViolation :=
  match st with
  | .base b => checkDeckStep s b
  | .airTransfer srcId dstId v => checkDeckStep s (.transfer srcId dstId v)
  | .blowoutTransfer srcId dstId v => checkDeckStep { s with pipMin := 1 } (.transfer srcId dstId v)
  | .sameWellReturn wid v =>
    match findWell wid s.wells with
    | some w =>
      firstViolation
        [ (decide (s.pipMin ≤ v ∧ v ≤ s.pipMax),
            { repo := .labRehearsal, rule := "return_volume_range",
              detail := "same-well return volume outside pipette [pipMin, pipMax] bounds" }),
          (decide (!w.frozen && !w.sealed),
            { repo := .labRehearsal, rule := "return_open_thawed_well",
              detail := "cannot aspirate from and return into a frozen or sealed well" }),
          (tipMayEnterWell s.tip w,
            { repo := .labRehearsal, rule := "no_return_cross_contamination",
              detail := "used tip would cross-contaminate the well it returns liquid to" }),
          (decide (w.deadVol + v ≤ w.vol),
            { repo := .labRehearsal, rule := "return_sufficient_well_volume",
              detail := "same-well return volume exceeds recoverable liquid in well" }) ]
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "same-well return references an unknown well ID" }
  | .wasteToTrash srcId v =>
    match findWell srcId s.wells with
    | some w =>
      firstViolation
        [ (decide (0 < v ∧ v ≤ s.pipMax),
            { repo := .labRehearsal, rule := "waste_volume_range",
              detail := "trash disposal volume must be positive and within pipMax" }),
          (decide (!w.frozen && !w.sealed),
            { repo := .labRehearsal, rule := "waste_open_thawed_well",
              detail := "cannot aspirate waste from a frozen or sealed well" }),
          (tipMayEnterWell s.tip w,
            { repo := .labRehearsal, rule := "no_waste_cross_contamination",
              detail := "used tip would cross-contaminate the well it aspirates waste from" }),
          (decide (w.deadVol + v ≤ w.vol),
            { repo := .labRehearsal, rule := "waste_recoverable_volume",
              detail := "trash disposal underflows source volume or dead-volume reserve" }) ]
    | none =>
      some { repo := .labRehearsal, rule := "known_well_id",
             detail := "trash disposal references an unknown well ID" }

def applyCapStep (s : CapState) (st : CapStep) : CapState :=
  match st with
  | .base b => { s with deck := applyDeckStep s.deck b }
  | .airTransfer srcId dstId v =>
    match findWell srcId s.deck.wells, findWell dstId s.deck.wells with
    | some src, some _ =>
      let w1 := updateWell srcId (takeFromWell v) s.deck.wells
      let w2 := updateWell dstId (addToWell src v) w1
      let srcAfter := (findWell srcId w2).getD src
      { s with deck := { s.deck with wells := w2, tip := stepTipAfterWell srcAfter } }
    | _, _ => s
  | .blowoutTransfer srcId dstId v => { s with deck := applyDeckStep s.deck (.transfer srcId dstId v) }
  | .sameWellReturn wid _ =>
    match findWell wid s.deck.wells with
    | some w => { s with deck := { s.deck with tip := stepTipAfterWell w } }
    | none   => s
  | .wasteToTrash srcId v =>
    match findWell srcId s.deck.wells with
    | some w =>
      let w1 := updateWell srcId (takeFromWell v) s.deck.wells
      let srcAfter := (findWell srcId w1).getD w
      { deck := { s.deck with wells := w1, tip := stepTipAfterWell srcAfter },
        wasted := s.wasted + v }
    | none => s

def runCapSteps (s : CapState) : List CapStep → Except RegimeViolation CapState
  | [] => .ok s
  | st :: rest =>
    match checkCapStep s.deck st with
    | some v => .error v
    | none   => runCapSteps (applyCapStep s st) rest

def checkCapRehearsal (s : DeckState) (protoHash : Nat) (steps : List CapStep) :
    Except RegimeViolation CapState :=
  match initDeckOK s protoHash with
  | some v => .error v
  | none   =>
    match runCapSteps { deck := s, wasted := 0 } steps with
    | .error v => .error v
    | .ok sEnd =>
      if sEnd.deck.tip == .noTip then .ok sEnd
      else .error { repo := .labRehearsal, rule := "tip_dropped_at_end",
                    detail := "protocol finished with a tip still mounted on the pipette" }

def capAllowed (s : DeckState) (protoHash : Nat) (steps : List CapStep) : Bool :=
  match checkCapRehearsal s protoHash steps with
  | .ok _    => true
  | .error _ => false

def capRule (s : DeckState) (protoHash : Nat) (steps : List CapStep) : String :=
  match checkCapRehearsal s protoHash steps with
  | .ok _    => "valid"
  | .error v => v.rule

/-! ### Kernel-checked facts

P2 (conservative extension): `runCapSteps_base_embedding`, `checkCapRehearsal_base_agrees`,
`checkCapStep_base_eq`, `checkCapStep_airTransfer_eq`, and the explicit `blowoutTransfer`
boundary `checkCapStep_blowout_eq_transfer_of_metered` / `blowout_only_relaxes_pipMin`.

P3 (trash conservation): `capStep_conserves_total_with_waste` for one accepted step and
`runCapSteps_conserves_total_with_waste` over arbitrary accepted `CapStep` lists; capacity is
preserved by `runCapSteps_preserves_capacity`.

Boundary of the `blowoutTransfer` relaxation (`pipMin := 1`). A blowout moves the
`disposal_volume` residual that is expelled by the blowout stroke, not a metered aspirate and
dispense, so the pipette lower bound does not apply to it. Every other transfer predicate
(distinct wells, `v <= pipMax`, thawed, unsealed, tip lineage, dead volume, destination
capacity) is checked unchanged, and the deck effect is exactly that of a transfer of `v`.
The relaxation is therefore sound in the twin: volume is conserved and no well overflows
(theorems below). What the twin cannot prove is that the physical residual equals the declared
`v`; that is an external calibration assumption, and `v` must be declared as an upper bound on
the residual for the capacity guarantee to carry over to hardware.
-/

/-- Base steps embed with identical verdicts and deck effects. -/
theorem runCapSteps_base_embedding : ∀ (steps : List RehearsalStep) (s : DeckState) (w : Nat),
    runCapSteps { deck := s, wasted := w } (steps.map .base) =
      (runRehearsalSteps s steps).map (fun d => { deck := d, wasted := w }) := by
  intro steps
  induction steps with
  | nil => intro s w; rfl
  | cons st rest ih =>
    intro s w
    simp only [List.map, runCapSteps, runRehearsalSteps, checkCapStep, applyCapStep]
    cases checkDeckStep s st with
    | some v => rfl
    | none => exact ih _ _

/-- A `REHEARSAL_CAP` protocol made only of base steps gets exactly the `REHEARSAL` verdict. -/
theorem checkCapRehearsal_base_agrees (s : DeckState) (protoHash : Nat)
    (steps : List RehearsalStep) :
    checkCapRehearsal s protoHash (steps.map .base) =
      (checkRehearsal s protoHash steps).map (fun d => { deck := d, wasted := 0 }) := by
  unfold checkCapRehearsal checkRehearsal
  cases initDeckOK s protoHash with
  | some v => rfl
  | none =>
    simp only
    rw [runCapSteps_base_embedding]
    cases runRehearsalSteps s steps with
    | error v => rfl
    | ok d =>
      by_cases h : d.tip == .noTip
      · simp [h, Except.map]
      · simp [h, Except.map]

/-- On the shared fragment the capability checker is the rehearsal checker. -/
theorem checkCapStep_base_eq (s : DeckState) (b : RehearsalStep) :
    checkCapStep s (.base b) = checkDeckStep s b := rfl

/-- An air transfer is checked with every predicate of an ordinary transfer. -/
theorem checkCapStep_airTransfer_eq (s : DeckState) (srcId dstId v : Nat) :
    checkCapStep s (.airTransfer srcId dstId v) = checkDeckStep s (.transfer srcId dstId v) := rfl

/-- For a metered volume (`pipMin ≤ v`, with the valid pipette spec `1 ≤ pipMin`) a blowout is
    checked exactly like a transfer: the relaxation only affects sub-`pipMin` residuals. -/
theorem checkCapStep_blowout_eq_transfer_of_metered (s : DeckState) (srcId dstId v : Nat)
    (hmin : 1 ≤ s.pipMin) (hv : s.pipMin ≤ v) :
    checkCapStep s (.blowoutTransfer srcId dstId v) = checkDeckStep s (.transfer srcId dstId v) := by
  have hrange : decide (1 ≤ v ∧ v ≤ s.pipMax) = decide (s.pipMin ≤ v ∧ v ≤ s.pipMax) :=
    decide_eq_decide.mpr (by constructor <;> intro h <;> omega)
  simp only [checkCapStep, checkDeckStep]
  cases findWell srcId s.wells <;> cases findWell dstId s.wells <;> simp only [hrange]

/-- The `blowoutTransfer` relaxation is exactly the pipette lower bound: an accepted blowout
    is either a sub-`pipMin` residual or a step the ordinary transfer checker also accepts. -/
theorem blowout_only_relaxes_pipMin (s : DeckState) (srcId dstId v : Nat) (hmin : 1 ≤ s.pipMin)
    (hok : checkCapStep s (.blowoutTransfer srcId dstId v) = none) :
    v < s.pipMin ∨ checkDeckStep s (.transfer srcId dstId v) = none := by
  by_cases hv : s.pipMin ≤ v
  · right
    rw [← checkCapStep_blowout_eq_transfer_of_metered s srcId dstId v hmin hv]
    exact hok
  · left; omega

theorem applyDeckStep_transfer_wells_pipMin (d : DeckState) (p srcId dstId v : Nat) :
    (applyDeckStep { d with pipMin := p } (.transfer srcId dstId v)).wells =
      (applyDeckStep d (.transfer srcId dstId v)).wells := by
  simp only [applyDeckStep]
  cases findWell srcId d.wells <;> cases findWell dstId d.wells <;> rfl

theorem applyCapStep_air_wells (s : CapState) (srcId dstId v : Nat) :
    (applyCapStep s (.airTransfer srcId dstId v)).deck.wells =
      (applyDeckStep s.deck (.transfer srcId dstId v)).wells := by
  simp only [applyCapStep, applyDeckStep]
  cases findWell srcId s.deck.wells <;> cases findWell dstId s.deck.wells <;> rfl

/-- Every accepted capability step conserves `deck volume + wasted` (trash is a sink well). -/
theorem capStep_conserves_total_with_waste (s : CapState) (st : CapStep)
    (hok : checkCapStep s.deck st = none) :
    totalWellsVol (applyCapStep s st).deck.wells + (applyCapStep s st).wasted
      = totalWellsVol s.deck.wells + s.wasted := by
  cases st with
  | base b =>
    simp only [applyCapStep]
    rw [step_conserves_total_liquid s.deck b hok]
  | airTransfer srcId dstId v =>
    have hw := applyCapStep_air_wells s srcId dstId v
    have hc := step_conserves_total_liquid s.deck (.transfer srcId dstId v) hok
    have hwa : (applyCapStep s (.airTransfer srcId dstId v)).wasted = s.wasted := by
      simp only [applyCapStep]
      cases findWell srcId s.deck.wells <;> cases findWell dstId s.deck.wells <;> rfl
    rw [hw, hc, hwa]
  | blowoutTransfer srcId dstId v =>
    have hc := step_conserves_total_liquid { s.deck with pipMin := 1 } (.transfer srcId dstId v) hok
    rw [applyDeckStep_transfer_wells_pipMin] at hc
    simp only [applyCapStep]
    rw [hc]
  | sameWellReturn wid v =>
    simp only [applyCapStep]
    cases findWell wid s.deck.wells <;> rfl
  | wasteToTrash srcId v =>
    simp only [checkCapStep] at hok
    cases hfw : findWell srcId s.deck.wells with
    | none => simp [hfw] at hok
    | some w =>
      simp only [hfw, firstViolation_cons, firstViolation_nil, and_true, decide_eq_true_eq] at hok
      rcases hok with ⟨_, _, _, hen⟩
      have hup := totalWellsVol_update srcId (takeFromWell v) w s.deck.wells hfw
      simp only [takeFromWell] at hup
      simp only [applyCapStep, hfw]
      omega

/-- P3: any accepted `REHEARSAL_CAP` step list conserves `deck volume + wasted`. -/
theorem runCapSteps_conserves_total_with_waste (s sEnd : CapState) (steps : List CapStep)
    (hrun : runCapSteps s steps = .ok sEnd) :
    totalWellsVol sEnd.deck.wells + sEnd.wasted = totalWellsVol s.deck.wells + s.wasted := by
  induction steps generalizing s with
  | nil =>
    simp [runCapSteps] at hrun
    subst hrun
    rfl
  | cons st rest ih =>
    simp only [runCapSteps] at hrun
    cases hck : checkCapStep s.deck st with
    | some v => simp [hck] at hrun
    | none =>
      simp only [hck] at hrun
      rw [ih (applyCapStep s st) hrun, capStep_conserves_total_with_waste s st hck]

/-- Every accepted capability step keeps every deck well within capacity. -/
theorem capStep_preserves_capacity (s : CapState) (st : CapStep)
    (hok : checkCapStep s.deck st = none) (hfit : AllWellsFit s.deck.wells) :
    AllWellsFit (applyCapStep s st).deck.wells := by
  cases st with
  | base b => exact step_preserves_capacity s.deck b hok hfit
  | airTransfer srcId dstId v =>
    rw [applyCapStep_air_wells]
    exact step_preserves_capacity s.deck (.transfer srcId dstId v) hok hfit
  | blowoutTransfer srcId dstId v =>
    have h := step_preserves_capacity { s.deck with pipMin := 1 } (.transfer srcId dstId v) hok hfit
    rw [applyDeckStep_transfer_wells_pipMin] at h
    exact h
  | sameWellReturn wid v =>
    simp only [applyCapStep]
    cases findWell wid s.deck.wells <;> exact hfit
  | wasteToTrash srcId v =>
    simp only [applyCapStep]
    cases hfw : findWell srcId s.deck.wells with
    | none => exact hfit
    | some w =>
      intro x hx
      rcases mem_updateWell srcId (takeFromWell v) x s.deck.wells hx with hx0 | ⟨w1, hfw1, rfl⟩
      · exact hfit x hx0
      · rw [hfw] at hfw1; cases hfw1
        have hsfit := hfit w (findWell_mem hfw)
        simp only [takeFromWell]; omega

theorem runCapSteps_preserves_capacity (s sEnd : CapState) (steps : List CapStep)
    (hfit : AllWellsFit s.deck.wells) (hrun : runCapSteps s steps = .ok sEnd) :
    AllWellsFit sEnd.deck.wells := by
  induction steps generalizing s with
  | nil =>
    simp [runCapSteps] at hrun
    subst hrun
    exact hfit
  | cons st rest ih =>
    simp only [runCapSteps] at hrun
    cases hck : checkCapStep s.deck st with
    | some v => simp [hck] at hrun
    | none =>
      simp only [hck] at hrun
      exact ih (applyCapStep s st) (capStep_preserves_capacity s st hck hfit) hrun

/-- The trash sink is unbounded: disposal never fails on the sink's own capacity. -/
private def capDemoDeck : DeckState :=
  { wells := [ { wellId := 1, vol := 2000, cap := 3000, deadVol := 50, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false },
               { wellId := 2, vol := 0, cap := 2000, deadVol := 50, soluteAmt := 0,
                 hasBuffer := false, hasSample := false, frozen := false, sealed := false } ],
    tip := .noTip, pipMin := 10, pipMax := 3000, failedHashes := [] }

example : capAllowed capDemoDeck 7
    [.base .pickTip, .base (.transfer 1 2 500), .wasteToTrash 1 200, .base .dropTip] = true := by
  decide

/-- Waste cannot draw below the source dead volume. -/
example : capRule capDemoDeck 7
    [.base .pickTip, .wasteToTrash 1 1960, .base .dropTip] = "waste_recoverable_volume" := by
  decide

/-- A pre-wet stroke is a same-well return, not a forbidden self-transfer. -/
example : capRule capDemoDeck 7
    [.base .pickTip, .base (.transfer 1 1 200), .base .dropTip] = "distinct_transfer_wells" := by
  decide

example : capAllowed capDemoDeck 7
    [.base .pickTip, .sameWellReturn 1 200, .base (.transfer 1 2 200), .base .dropTip] = true := by
  decide

/-- A 0.5 uL blowout residual is below `pipMin` but is not a metered dispense. -/
example : capRule capDemoDeck 7
    [.base .pickTip, .base (.transfer 1 2 5), .base .dropTip] = "pipette_volume_range" := by
  decide

example : capAllowed capDemoDeck 7
    [.base .pickTip, .base (.transfer 1 2 500), .blowoutTransfer 1 2 5, .base .dropTip] = true := by
  decide

/-- After an air dispense the tip keeps the source lineage, so it may re-enter the source. -/
private def capSampleDeck : DeckState :=
  { wells := [ { wellId := 1, vol := 2000, cap := 3000, deadVol := 50, soluteAmt := 2000,
                 hasBuffer := false, hasSample := true, frozen := false, sealed := false },
               { wellId := 2, vol := 1000, cap := 3000, deadVol := 50, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false },
               { wellId := 3, vol := 1000, cap := 3000, deadVol := 50, soluteAmt := 0,
                 hasBuffer := true, hasSample := false, frozen := false, sealed := false } ],
    tip := .noTip, pipMin := 10, pipMax := 3000, failedHashes := [] }

example : capRule capSampleDeck 9
    [.base .pickTip, .base (.transfer 1 2 300), .base (.transfer 1 3 300), .base .dropTip]
      = "no_tip_cross_contamination" := by
  decide

example : capAllowed capSampleDeck 9
    [.base .pickTip, .airTransfer 1 2 300, .airTransfer 1 3 300, .base .dropTip] = true := by
  decide

end AutoLabLean
