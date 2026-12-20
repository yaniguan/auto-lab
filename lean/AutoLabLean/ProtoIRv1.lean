import AutoLabLean.FuzzyIR
import AutoLabLean.ProtoIR
import AutoLabLean.LexiconGenerated
/-!
# AutoLabLean.ProtoIRv1: Unified Verifiable Fuzzy-Modal Protocol DAG IR (`protoir/v1`)

Merges:
1. `ProtoIR v0` (`Span`, `canonicalResource`, environment-owned `envSourceIds`, lossless round-trip),
2. `FuzzyLabIR` (exact fixed-point `Int` trapezoidal `FuzzyVal`, outward-rounded permille `alpha`-cuts,
   coupled `nL`/`fmol` well state, `observeUntil` modal firewall),
3. `ProtocolDAG` (concurrent `branchId`, `RAW`/`WAR`/`WAW` temporal edges, rank acyclicity certificate),
4. `AlignIR` (8-kind `HoleKindV1`, 6-kind `ProvenanceKindV1`, 4-tier `CargoFragilityV1`,
   `NegativeConstraintV1`).

Zero `sorry`, zero custom axioms, zero `native_decide`.
-/

namespace AutoLabLean.ProtoIRv1

open AutoLabLean.FuzzyIR
open AutoLabLean.ProtoIR (Span)

inductive CargoFragilityV1 where
  | robustBuffer
  | viscousGlycerol
  | proteinComplex
  | fragileGenomicOrCell
  deriving DecidableEq, Repr, BEq

def CargoFragilityV1.maxShear : CargoFragilityV1 → Int
  | .robustBuffer         => 3000
  | .viscousGlycerol      => 900
  | .proteinComplex       => 600
  | .fragileGenomicOrCell => 350

def CargoFragilityV1.toStr : CargoFragilityV1 → String
  | .robustBuffer         => "robustBuffer"
  | .viscousGlycerol      => "viscousGlycerol"
  | .proteinComplex       => "proteinComplex"
  | .fragileGenomicOrCell => "fragileGenomicOrCell"

inductive HoleKindV1 where
  | tacit
  | endpoint
  | judgment
  | missingSlot
  | coreference
  | externalRef
  | contradiction
  | stratum3Oracle
  deriving DecidableEq, Repr, BEq

def HoleKindV1.isBlocking : HoleKindV1 → Bool
  | .judgment | .missingSlot | .coreference | .externalRef | .contradiction => true
  | .tacit | .endpoint | .stratum3Oracle => false

def HoleKindV1.toStr : HoleKindV1 → String
  | .tacit          => "tacit"
  | .endpoint       => "endpoint"
  | .judgment       => "judgment"
  | .missingSlot    => "missing_slot"
  | .coreference    => "coreference"
  | .externalRef    => "external_ref"
  | .contradiction  => "contradiction"
  | .stratum3Oracle => "stratum3_oracle"

inductive ProvenanceKindV1 where
  | sourceLiteral
  | lexiconEntry
  | contextualMeet
  | sensorObligation
  | empiricalOracle
  | humanConfirm
  deriving DecidableEq, Repr, BEq

def ProvenanceKindV1.toStr : ProvenanceKindV1 → String
  | .sourceLiteral    => "source_literal"
  | .lexiconEntry     => "lexicon_entry"
  | .contextualMeet   => "contextual_meet"
  | .sensorObligation => "sensor_obligation"
  | .empiricalOracle  => "empirical_oracle"
  | .humanConfirm     => "human_confirm"

inductive NegativeConstraintV1 where
  | forbidVortex
  | avoidBubbles
  | protectFromLight
  | inertAtmosphere
  | asepticZone
  | fumeHood
  | doNotDisturbPellet
  | noOverDry
  deriving DecidableEq, Repr, BEq

def NegativeConstraintV1.toStr : NegativeConstraintV1 → String
  | .forbidVortex       => "forbid_vortex"
  | .avoidBubbles       => "avoid_bubbles"
  | .protectFromLight   => "protect_from_light"
  | .inertAtmosphere    => "inert_atmosphere"
  | .asepticZone        => "aseptic_zone"
  | .fumeHood           => "fume_hood"
  | .doNotDisturbPellet => "do_not_disturb_pellet"
  | .noOverDry          => "no_over_dry"

structure HoleV1 where
  kind             : HoleKindV1
  raw              : String
  dimension        : String
  sensorObligation : String
  timeoutS         : Nat
  src              : Span
  deriving DecidableEq, Repr, BEq

structure WellV1 where
  wellId         : Nat
  name           : String
  initVolNl      : Int
  deadVolNl      : Int
  capVolNl       : Int
  initSoluteFmol : Int
  sealed         : Bool
  frozen         : Bool
  fragility      : CargoFragilityV1
  deriving DecidableEq, Repr, BEq

inductive OpV1 where
  | pick
  | drop
  | seal (well : Nat)
  | thaw (well : Nat)
  | xfer (kind src dst : Nat) (volNl : FuzzyVal) (pipTolNl : Int) (lagS : FuzzyVal) (maxLagS : Option Int)
  | mix (well : Nat) (shear : FuzzyVal) (strokes : FuzzyVal)
  | inc (well : Nat) (tempDeciC : FuzzyVal) (durS : FuzzyVal) (evapNlPerHour : Int)
  | centrifuge (well : Nat) (rcfXg : FuzzyVal) (durS : FuzzyVal)
  | observeUntil (well : Nat) (phenom sensorId : String) (winS : FuzzyVal) (hardCutoffS : Int)
  | makeUpToVol (well : Nat) (solvent : String) (targetVolNl : FuzzyVal)
  | reflux (well : Nat) (solvent : String) (tempDeciC : FuzzyVal) (durS : FuzzyVal)
  | separatePhase (well : Nat) (targetPhase sensorId : String)
  | manualTacit (well : Nat) (action : String)
  deriving DecidableEq, Repr, BEq

def canonicalResourceV1 : OpV1 → String
  | .pick | .drop | .xfer .. | .mix .. | .makeUpToVol .. => "pipette"
  | .seal ..                                              => "sealer"
  | .thaw ..                                              => "thaw_station"
  | .inc .. | .reflux ..                                  => "thermal_module"
  | .centrifuge ..                                        => "centrifuge"
  | .observeUntil .. | .separatePhase ..                  => "sensor_station"
  | .manualTacit ..                                       => "manual_operator"

structure StepV1 where
  stepId         : Nat
  op             : OpV1
  branchId       : String
  resource       : String
  src            : Span
  fragility      : CargoFragilityV1
  negConstraints : List NegativeConstraintV1
  provKind       : ProvenanceKindV1
  holes          : List HoleV1
  deriving DecidableEq, Repr, BEq

structure EdgeV1 where
  src     : Nat
  dst     : Nat
  hazard  : String
  minLagS : FuzzyVal
  maxLagS : Option Int
  deriving DecidableEq, Repr, BEq

structure RankEntryV1 where
  stepId : Nat
  rank   : Nat
  deriving DecidableEq, Repr, BEq

structure ProtocolV1 where
  name           : String
  lexiconVersion : String
  sourceLen      : Nat
  wells          : List WellV1
  steps          : List StepV1
  edges          : List EdgeV1
  ranks          : List RankEntryV1
  caps           : WorkcellCapabilities
  envSourceIds   : List (Nat × Span)
  deriving DecidableEq, Repr

/-! ## Abstract Fixed-Point Well State & Soundness Verification -/

structure WellStateV1 where
  volNl      : Interval
  soluteFmol : Interval
  deadVolNl  : Int
  capVolNl   : Int
  sealed     : Bool
  frozen     : Bool
  fragility  : CargoFragilityV1
  deriving DecidableEq, Repr

def initStateV1 (ws : List WellV1) : List (Nat × WellStateV1) :=
  ws.map fun w =>
    (w.wellId, {
      volNl := { lo := w.initVolNl, hi := w.initVolNl },
      soluteFmol := { lo := w.initSoluteFmol, hi := w.initSoluteFmol },
      deadVolNl := w.deadVolNl,
      capVolNl := w.capVolNl,
      sealed := w.sealed,
      frozen := w.frozen,
      fragility := w.fragility
    })

def lookupWellV1 (st : List (Nat × WellStateV1)) (wid : Nat) : Option WellStateV1 :=
  (st.find? (fun p => p.1 == wid)).map Prod.snd

def updateWellV1 (st : List (Nat × WellStateV1)) (wid : Nat) (ws : WellStateV1) :
    List (Nat × WellStateV1) :=
  st.map (fun p => if p.1 == wid then (wid, ws) else p)

def lookupRankV1 (ranks : List RankEntryV1) (sid : Nat) : Option Nat :=
  (ranks.find? (fun r => r.stepId == sid)).map RankEntryV1.rank

def stepAtAlphaV1 (alpha : Nat) (caps : WorkcellCapabilities)
    (st : List (Nat × WellStateV1)) (step : StepV1) :
    Except String (List (Nat × WellStateV1)) := do
  match step.op with
  | .pick | .drop => pure st
  | .seal wid =>
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    pure (updateWellV1 st wid { ws with sealed := true })
  | .thaw wid =>
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    pure (updateWellV1 st wid { ws with frozen := false })
  | .xfer _ src dst vol pipTol lag maxLag =>
    if src == dst then throw s!"self-transfer on well {src}"
    if !vol.wfB || !lag.wfB then throw s!"malformed fuzzy trapezoid on transfer({src}->{dst})"
    let some wsSrc := lookupWellV1 st src | throw s!"undeclared src well {src}"
    let some wsDst := lookupWellV1 st dst | throw s!"undeclared dst well {dst}"
    if wsSrc.frozen || wsDst.frozen then throw s!"frozen well on transfer({src}->{dst})"
    if wsSrc.sealed || wsDst.sealed then throw s!"sealed well on transfer({src}->{dst})"
    let tol := max 0 pipTol
    let baseIv := vol.alphaCut alpha
    let effIv : Interval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
    if effIv.lo ≤ 0 then throw s!"non-positive transfer volume lower bound {effIv.lo}"
    let newSrcVol := wsSrc.volNl.sub effIv
    let newDstVol := wsDst.volNl.add effIv
    if newSrcVol.lo < wsSrc.deadVolNl then throw s!"dead-volume underflow on well {src}"
    if newDstVol.hi > wsDst.capVolNl then throw s!"capacity overflow on well {dst}"
    match maxLag with
    | some ml =>
      if (lag.alphaCut alpha).hi > ml then throw s!"quench lag exceeds deadline {ml}s"
    | none => pure ()
    let movedSol := movedSoluteInterval wsSrc.volNl wsSrc.soluteFmol effIv
    let wsSrc' := { wsSrc with volNl := newSrcVol, soluteFmol := clampNonnegInterval (wsSrc.soluteFmol.sub movedSol) }
    let wsDst' := { wsDst with volNl := newDstVol, soluteFmol := wsDst.soluteFmol.add movedSol }
    pure (updateWellV1 (updateWellV1 st src wsSrc') dst wsDst')
  | .mix wid shear strokes =>
    if !shear.wfB || !strokes.wfB then throw s!"malformed fuzzy trapezoid on mix({wid})"
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    if ws.frozen then throw s!"frozen well {wid} during mix"
    let shIv := shear.alphaCut alpha
    let stIv := strokes.alphaCut alpha
    if step.negConstraints.any (· == .forbidVortex) && shIv.hi ≥ 800 then
      throw s!"negative constraint forbid_vortex violated on well {wid}"
    if shIv.hi > ws.fragility.maxShear then
      throw s!"shear {shIv.hi} exceeds cargo limit {ws.fragility.maxShear} on well {wid}"
    if stIv.lo < 3 then
      throw s!"insufficient mix strokes {stIv.lo} < 3 on well {wid}"
    pure st
  | .inc wid temp dur evapRate =>
    if !temp.wfB || !dur.wfB then throw s!"malformed fuzzy trapezoid on inc({wid})"
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    let tIv := temp.alphaCut alpha
    let dIv := dur.alphaCut alpha
    if tIv.hi ≥ 800 && !ws.sealed then
      throw s!"high-temperature incubation ({tIv.hi} deciC) requires seal on well {wid}"
    let ev := evapInterval ws.sealed evapRate dIv
    let newVol := ws.volNl.sub ev
    if newVol.lo < ws.deadVolNl then
      throw s!"evaporation underflow on well {wid}"
    pure (updateWellV1 st wid { ws with volNl := newVol })
  | .centrifuge wid rcf dur =>
    if !rcf.wfB || !dur.wfB then throw s!"malformed fuzzy trapezoid on centrifuge({wid})"
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    if !ws.sealed then throw s!"unsealed well {wid} during centrifuge"
    pure st
  | .observeUntil wid phenom sensorId win cutoff =>
    if !win.wfB then throw s!"malformed fuzzy window on observeUntil({phenom})"
    let some _ := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    if !(caps.availableSensors.any (· == sensorId)) && !caps.humanWatchpoint then
      throw s!"epistemic sensor required: '{sensorId}' for '{phenom}'"
    if (win.alphaCut alpha).hi > cutoff then
      throw s!"observeUntil tail exceeds hard cutoff {cutoff}s"
    pure st
  | .makeUpToVol wid _ target =>
    if !target.wfB then throw s!"malformed fuzzy target on makeUpToVol({wid})"
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    let tgtIv := target.alphaCut alpha
    if tgtIv.lo < ws.volNl.hi then
      throw s!"makeUpToVol target lower bound {tgtIv.lo} < current max volume {ws.volNl.hi}"
    if tgtIv.hi > ws.capVolNl then
      throw s!"makeUpToVol target upper bound {tgtIv.hi} > cap {ws.capVolNl}"
    pure (updateWellV1 st wid { ws with volNl := tgtIv })
  | .reflux wid _ temp dur =>
    if !temp.wfB || !dur.wfB then throw s!"malformed fuzzy trapezoid on reflux({wid})"
    let some ws := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    if !ws.sealed then throw s!"reflux requires sealed/condenser well {wid}"
    pure st
  | .separatePhase wid _ sensorId =>
    let some _ := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    if !(caps.availableSensors.any (· == sensorId)) && !caps.humanWatchpoint then
      throw s!"epistemic sensor required: '{sensorId}' for phase separation"
    pure st
  | .manualTacit wid _ =>
    let some _ := lookupWellV1 st wid | throw s!"undeclared well {wid}"
    pure st

def runAtAlphaV1 (alpha : Nat) (p : ProtocolV1) : Except String (List (Nat × WellStateV1)) := do
  for w in p.wells do
    if !(0 ≤ w.deadVolNl && w.deadVolNl ≤ w.initVolNl && w.initVolNl ≤ w.capVolNl && 0 ≤ w.initSoluteFmol) then
      throw s!"invalid well bounds on {w.name}"
  p.steps.foldlM (stepAtAlphaV1 alpha p.caps) (initStateV1 p.wells)

/-! ## Compiled Checks & Kernel-Checked Soundness Theorems -/

def nonVacuousV1 (p : ProtocolV1) : Bool := !p.steps.isEmpty

def resourcesCanonicalV1 (p : ProtocolV1) : Bool :=
  p.steps.all fun st => st.resource == canonicalResourceV1 st.op

def spansInSourceV1 (p : ProtocolV1) : Bool :=
  p.steps.all (fun st => st.src.lo < st.src.hi && st.src.hi ≤ p.sourceLen)

def endpointsGuardedV1 (p : ProtocolV1) : Bool :=
  p.steps.all fun st =>
    st.holes.all fun h => h.kind != .endpoint || h.sensorObligation != ""

def noBlockingHolesV1 (p : ProtocolV1) : Bool :=
  p.steps.all fun st => st.holes.all fun h => !h.kind.isBlocking

def acyclicRanksV1 (p : ProtocolV1) : Bool :=
  p.edges.all fun e =>
    match lookupRankV1 p.ranks e.src, lookupRankV1 p.ranks e.dst with
    | some rs, some rd => rs < rd
    | _, _ => false

def faithfulSourceV1 (p : ProtocolV1) : Bool :=
  decide (p.steps.map (fun st => (st.stepId, st.src)) = p.envSourceIds)

def supportSafeV1 (p : ProtocolV1) : Bool :=
  match runAtAlphaV1 0 p with
  | .ok _ => true
  | .error _ => false

def checkV1 (p : ProtocolV1) : Bool :=
  nonVacuousV1 p && resourcesCanonicalV1 p && spansInSourceV1 p &&
  endpointsGuardedV1 p && noBlockingHolesV1 p && acyclicRanksV1 p &&
  faithfulSourceV1 p && supportSafeV1 p

theorem checkV1_nonempty {p : ProtocolV1} (h : checkV1 p = true) : p.steps ≠ [] := by
  intro hnil
  simp [checkV1, nonVacuousV1, hnil] at h

theorem checkV1_resources {p : ProtocolV1} (h : checkV1 p = true) :
    ∀ st ∈ p.steps, st.resource = canonicalResourceV1 st.op := by
  simp only [checkV1, nonVacuousV1, resourcesCanonicalV1, Bool.and_eq_true,
             List.all_eq_true, beq_iff_eq] at h
  exact h.1.1.1.1.1.1.2

theorem checkV1_no_blocking_holes {p : ProtocolV1} (h : checkV1 p = true) :
    ∀ st ∈ p.steps, ∀ hl ∈ st.holes, hl.kind.isBlocking = false := by
  simp only [checkV1, noBlockingHolesV1, Bool.and_eq_true, List.all_eq_true,
             Bool.not_eq_true'] at h
  exact h.1.1.1.2

theorem checkV1_acyclic_ranks {p : ProtocolV1} (h : checkV1 p = true) :
    acyclicRanksV1 p = true := by
  simp only [checkV1, Bool.and_eq_true] at h
  exact h.1.1.2

theorem checkV1_faithful {p : ProtocolV1} (h : checkV1 p = true) :
    p.steps.map (fun st => (st.stepId, st.src)) = p.envSourceIds := by
  simp only [checkV1, faithfulSourceV1, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

theorem checkV1_support_verified {p : ProtocolV1} (h : checkV1 p = true) :
    ∃ stEnd, runAtAlphaV1 0 p = .ok stEnd := by
  simp only [checkV1, supportSafeV1, Bool.and_eq_true] at h
  cases hrun : runAtAlphaV1 0 p with
  | ok stEnd => exact ⟨stEnd, rfl⟩
  | error e => rw [hrun] at h; simp at h

/-! ## Canonical Lossless Text Rendering (`IR -> Lean -> renderV1 -> IR`) -/

def renderFuzzy (q : FuzzyVal) : String :=
  s!"{q.suppLo},{q.coreLo},{q.coreHi},{q.suppHi},{q.label}"

def renderOptInt : Option Int → String
  | none => "none"
  | some v => toString v

def renderOpV1 : OpV1 → String
  | .pick => "pick"
  | .drop => "drop"
  | .seal w => s!"seal {w}"
  | .thaw w => s!"thaw {w}"
  | .xfer k a b v tol lag ml => s!"xfer {k} {a} {b} {renderFuzzy v} {tol} {renderFuzzy lag} {renderOptInt ml}"
  | .mix w sh st => s!"mix {w} {renderFuzzy sh} {renderFuzzy st}"
  | .inc w t d ev => s!"inc {w} {renderFuzzy t} {renderFuzzy d} {ev}"
  | .centrifuge w r d => s!"centrifuge {w} {renderFuzzy r} {renderFuzzy d}"
  | .observeUntil w ph sid win hc => s!"observeUntil {w} {ph} {sid} {renderFuzzy win} {hc}"
  | .makeUpToVol w solv tgt => s!"makeUpToVol {w} {solv} {renderFuzzy tgt}"
  | .reflux w solv t d => s!"reflux {w} {solv} {renderFuzzy t} {renderFuzzy d}"
  | .separatePhase w tp sid => s!"separatePhase {w} {tp} {sid}"
  | .manualTacit w act => s!"manualTacit {w} {act}"

def renderHoleV1 (h : HoleV1) : String :=
  s!"{h.kind.toStr};{h.raw};{h.dimension};{h.sensorObligation};{h.timeoutS};{h.src.lo};{h.src.hi}"

def renderV1 (p : ProtocolV1) : String :=
  let sens := String.intercalate "," p.caps.availableSensors
  let hw := if p.caps.humanWatchpoint then "1" else "0"
  let hdr := s!"P1|{p.name}|{p.lexiconVersion}|{p.sourceLen}|{sens}|{hw}"
  let ws := p.wells.map fun w =>
    s!"W1|{w.wellId}|{w.name}|{w.initVolNl}|{w.deadVolNl}|{w.capVolNl}|{w.initSoluteFmol}|{if w.sealed then "1" else "0"}|{if w.frozen then "1" else "0"}|{w.fragility.toStr}"
  let ss := p.steps.map fun st =>
    let ncs := String.intercalate "," (st.negConstraints.map NegativeConstraintV1.toStr)
    let hls := String.intercalate "~" (st.holes.map renderHoleV1)
    s!"S1|{st.stepId}|{renderOpV1 st.op}|{st.branchId}|{st.resource}|{st.src.lo}|{st.src.hi}|{st.fragility.toStr}|{ncs}|{st.provKind.toStr}|{hls}"
  let es := p.edges.map fun e =>
    s!"E1|{e.src}|{e.dst}|{e.hazard}|{renderFuzzy e.minLagS}|{renderOptInt e.maxLagS}"
  let rs := p.ranks.map fun r => s!"R1|{r.stepId}|{r.rank}"
  let os := p.envSourceIds.map fun (sid, sp) => s!"O1|{sid}|{sp.lo}|{sp.hi}"
  String.intercalate "\n" ([hdr] ++ ws ++ ss ++ es ++ rs ++ os)

end AutoLabLean.ProtoIRv1
