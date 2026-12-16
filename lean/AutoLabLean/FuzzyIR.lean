/-!
# AutoLabLean.FuzzyIR: Verifiable Fuzzy-Modal Protocol Intermediate Representation

Formalizes `FuzzyLabIR` — Auto-Lab's verifiable intermediate representation for wet-lab
biological and chemical protocols carrying linguistic, metrological, and phenomenological
uncertainty:

1. **Exact Fixed-Point Trapezoidal Fuzzy Domain (`Interval`, `FuzzyVal`)**:
   Outward-rounded permille `α`-cuts (`α ∈ [0, 1000]‰`) over `Int` (`nL`, `fmol`, `s`,
   `0.1 °C`, `s⁻¹`) with zero IEEE-754 floating-point drift, contextual fuzzy meet (`⊓`),
   and midpoint core defuzzification.
2. **Solute-Conserving Fuzzy Well State (`AbstractWellState`)**:
   Propagates coupled `volNl : Interval` (nanoliters) and `soluteFmol : Interval`
   (scaled femtomoles) across multi-step pipetting (`±pipTolNl`) and unsealed thermal
   evaporation (`evapInterval`).
3. **Dual Possibility (`Π`) / Necessity (`N`) 4-Valued Decision Lattice & `α*` Narrowing**:
   Classifies protocols into `necessarilySafe`, `coreSafeNeedsNarrowing` (with binary-search
   minimal safe confidence cut `findMinSafeAlphaPermille` in `[0, 1000]‰` and certified
   envelope narrowing `narrowProgramToAlpha` / `narrowProgramToCore`),
   `epistemicSensorRequired` (open-world `observeUntil` modal firewall), and
   `necessarilyUnsafe`.
4. **Machine-Checked Soundness Meta-Theorems**:
   Proved with zero `sorry`, zero custom axioms, and zero `native_decide`.
-/

namespace AutoLabLean.FuzzyIR

/-! ## 1. Exact Closed Integer Intervals & Outward-Rounded Permille `α`-Cuts -/

/-- Closed integer interval `[lo, hi]` representing exact scaled physical quantities
    (`1 nL` volume, `1 fmol` solute, `1 s` duration, `0.1 °C` temperature, `1 s⁻¹` shear). -/
@[ext]
structure Interval where
  lo : Int
  hi : Int
  deriving DecidableEq, Repr

def Interval.wf (iv : Interval) : Prop := iv.lo ≤ iv.hi

def Interval.mem (x : Int) (iv : Interval) : Prop := iv.lo ≤ x ∧ x ≤ iv.hi

def Interval.subsetB (a b : Interval) : Bool :=
  decide (b.lo ≤ a.lo ∧ a.hi ≤ b.hi)

def Interval.overlapsB (a b : Interval) : Bool :=
  decide (max a.lo b.lo ≤ min a.hi b.hi)

def Interval.intersect (a b : Interval) : Option Interval :=
  if max a.lo b.lo ≤ min a.hi b.hi then
    some { lo := max a.lo b.lo, hi := min a.hi b.hi }
  else
    none

def Interval.add (a b : Interval) : Interval :=
  { lo := a.lo + b.lo, hi := a.hi + b.hi }

def Interval.sub (a b : Interval) : Interval :=
  { lo := a.lo - b.hi, hi := a.hi - b.lo }

def clampNonnegInterval (iv : Interval) : Interval :=
  { lo := max 0 iv.lo, hi := max 0 iv.hi }

theorem interval_add_mem_sound {a b : Interval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.add b).mem (x + y) := by
  simp only [Interval.mem, Interval.add] at *
  omega

theorem interval_sub_mem_sound {a b : Interval} {x y : Int}
    (hx : a.mem x) (hy : b.mem y) : (a.sub b).mem (x - y) := by
  simp only [Interval.mem, Interval.sub] at *
  omega

theorem interval_subsetB_sound {a b : Interval} {x : Int}
    (hsub : a.subsetB b = true) (hx : a.mem x) : b.mem x := by
  simp only [Interval.subsetB, decide_eq_true_eq] at hsub
  simp only [Interval.mem] at *
  omega

theorem interval_intersect_mem_iff {a b iv : Interval} {x : Int}
    (hinter : Interval.intersect a b = some iv) :
    iv.mem x ↔ (a.mem x ∧ b.mem x) := by
  unfold Interval.intersect at hinter
  split at hinter
  · injection hinter with heq
    subst heq
    simp only [Interval.mem]
    omega
  · contradiction

theorem interval_intersect_none_disjoint {a b : Interval}
    (hnone : Interval.intersect a b = none) :
    ∀ x : Int, ¬(a.mem x ∧ b.mem x) := by
  unfold Interval.intersect at hnone
  split at hnone
  · contradiction
  · intro x ⟨hxa, hxb⟩
    simp only [Interval.mem] at hxa hxb
    omega

/-- Trapezoidal fuzzy quantity `⟨suppLo, coreLo, coreHi, suppHi⟩`:
    - `[coreLo, coreHi]` (`α = 1000‰`) is the canonical `1`-cut core.
    - `[suppLo, suppHi]` (`α = 0‰`) is the full plausible `0`-cut support. -/
structure FuzzyVal where
  suppLo : Int
  coreLo : Int
  coreHi : Int
  suppHi : Int
  label  : String := "crisp"
  deriving DecidableEq, Repr

def FuzzyVal.wfB (q : FuzzyVal) : Bool :=
  decide (q.suppLo ≤ q.coreLo ∧ q.coreLo ≤ q.coreHi ∧ q.coreHi ≤ q.suppHi)

def FuzzyVal.crisp (v : Int) (lbl : String := "crisp") : FuzzyVal :=
  { suppLo := v, coreLo := v, coreHi := v, suppHi := v, label := lbl }

def FuzzyVal.withTol (v tol : Int) (lbl : String := "tol") : FuzzyVal :=
  let t := if 0 ≤ tol then tol else 0
  { suppLo := v - t, coreLo := v, coreHi := v, suppHi := v + t, label := lbl }

def FuzzyVal.coreInterval (q : FuzzyVal) : Interval :=
  { lo := q.coreLo, hi := q.coreHi }

def FuzzyVal.supportInterval (q : FuzzyVal) : Interval :=
  { lo := q.suppLo, hi := q.suppHi }

/-- Canonical defuzzification: lower-midpoint `(coreLo + coreHi) / 2` of the `1`-cut core. -/
def FuzzyVal.defuzzCore (q : FuzzyVal) : Int :=
  (q.coreLo + q.coreHi) / 2

/-- Outward-rounded conservative integer `α`-cut for `α ∈ [0, 1000]` permille:
    `lo(α) = suppLo + ((coreLo - suppLo) * min α 1000) / 1000`
    `hi(α) = suppHi - ((suppHi - coreHi) * min α 1000) / 1000`. -/
def FuzzyVal.alphaCut (q : FuzzyVal) (alphaPermille : Nat) : Interval :=
  { lo := q.suppLo + ((q.coreLo - q.suppLo) * min (alphaPermille : Int) 1000) / 1000
    hi := q.suppHi - ((q.suppHi - q.coreHi) * min (alphaPermille : Int) 1000) / 1000 }

theorem alphaCut_zero (q : FuzzyVal) :
    q.alphaCut 0 = q.supportInterval := by
  have hm0 : min ((0 : Nat) : Int) 1000 = 0 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.supportInterval, hm0,
                     Int.mul_zero, Int.zero_ediv, Int.add_zero, Int.sub_zero]

theorem alphaCut_thousand (q : FuzzyVal) :
    q.alphaCut 1000 = q.coreInterval := by
  have h1 : ((q.coreLo - q.suppLo) * 1000) / 1000 = q.coreLo - q.suppLo :=
    Int.mul_ediv_cancel (q.coreLo - q.suppLo) (by decide)
  have h2 : ((q.suppHi - q.coreHi) * 1000) / 1000 = q.suppHi - q.coreHi :=
    Int.mul_ediv_cancel (q.suppHi - q.coreHi) (by decide)
  have hm : min ((1000 : Nat) : Int) 1000 = 1000 := by decide
  ext <;> simp only [FuzzyVal.alphaCut, FuzzyVal.coreInterval, hm, h1, h2] <;> omega

/-- Fundamental Antitone Nesting Theorem of `α`-cuts:
    Higher confidence `α₂ ≥ α₁` yields a nested sub-interval `[q]_{α₂} ⊆ [q]_{α₁}`. -/
theorem alphaCut_antitone (q : FuzzyVal) (hwf : q.wfB = true)
    {a1 a2 : Nat} (hle : a1 ≤ a2) :
    ∀ x : Int, (q.alphaCut a2).mem x → (q.alphaCut a1).mem x := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  intro x hx
  simp only [FuzzyVal.alphaCut, Interval.mem] at *
  have hmle : min (a1 : Int) 1000 ≤ min (a2 : Int) 1000 := by omega
  have hd1 : 0 ≤ q.coreLo - q.suppLo := by omega
  have hd2 : 0 ≤ q.suppHi - q.coreHi := by omega
  have hmul1 : (q.coreLo - q.suppLo) * min (a1 : Int) 1000 ≤
               (q.coreLo - q.suppLo) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd1
  have hmul2 : (q.suppHi - q.coreHi) * min (a1 : Int) 1000 ≤
               (q.suppHi - q.coreHi) * min (a2 : Int) 1000 :=
    Int.mul_le_mul_of_nonneg_left hmle hd2
  have hdiv1 : ((q.coreLo - q.suppLo) * min (a1 : Int) 1000) / 1000 ≤
               ((q.coreLo - q.suppLo) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul1
  have hdiv2 : ((q.suppHi - q.coreHi) * min (a1 : Int) 1000) / 1000 ≤
               ((q.suppHi - q.coreHi) * min (a2 : Int) 1000) / 1000 :=
    Int.ediv_le_ediv (by decide) hmul2
  omega

theorem defuzzCore_mem_core (q : FuzzyVal) (hwf : q.wfB = true) :
    q.coreInterval.mem q.defuzzCore := by
  simp only [FuzzyVal.wfB, decide_eq_true_eq] at hwf
  simp only [FuzzyVal.coreInterval, FuzzyVal.defuzzCore, Interval.mem]
  omega

theorem defuzzCore_mem_support (q : FuzzyVal) (hwf : q.wfB = true) :
    q.supportInterval.mem q.defuzzCore := by
  have hcore := defuzzCore_mem_core q hwf
  rw [← alphaCut_thousand q] at hcore
  have h0 := alphaCut_antitone q hwf (a1 := 0) (a2 := 1000) (by decide) q.defuzzCore hcore
  rwa [alphaCut_zero q] at h0

/-- Contextual Fuzzy Meet (`q1 ⊓ q2`): refines a lexical fuzzy prior (e.g. `~brieflyDry`)
    with an explicit parenthetical hint (e.g. `(10-15 min)`), returning `none` on contradiction. -/
def FuzzyVal.meet (q1 q2 : FuzzyVal) : Option FuzzyVal :=
  match Interval.intersect q1.supportInterval q2.supportInterval with
  | none => none
  | some supp =>
    match Interval.intersect q1.coreInterval q2.coreInterval with
    | some core =>
      some { suppLo := supp.lo, coreLo := max supp.lo core.lo,
             coreHi := min supp.hi core.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }
    | none =>
      some { suppLo := supp.lo, coreLo := supp.lo,
             coreHi := supp.hi, suppHi := supp.hi,
             label := q1.label ++ "⊓" ++ q2.label }

/-- Total DSL wrapper for contextual meet: produces an invalid (`wfB = false`) sentinel
    trapezoid when `q1` and `q2` contradict so `stepAtAlpha` statically rejects contradictory SOPs. -/
def FuzzyVal.meetOrContradict (q1 q2 : FuzzyVal) : FuzzyVal :=
  match FuzzyVal.meet q1 q2 with
  | some q => q
  | none   => { suppLo := 1, coreLo := 1, coreHi := 0, suppHi := 0,
                label := "CONTRADICTION(" ++ q1.label ++ "⊓" ++ q2.label ++ ")" }

theorem meet_none_implies_contradiction {q1 q2 : FuzzyVal}
    (hnone : FuzzyVal.meet q1 q2 = none) :
    ∀ x : Int, ¬(q1.supportInterval.mem x ∧ q2.supportInterval.mem x) := by
  unfold FuzzyVal.meet at hnone
  cases hs : Interval.intersect q1.supportInterval q2.supportInterval with
  | none => exact interval_intersect_none_disjoint hs
  | some supp =>
    rw [hs] at hnone
    cases hc : Interval.intersect q1.coreInterval q2.coreInterval <;>
      simp [hc] at hnone

/-! ## 2. `FuzzyLabIR` Syntax, Solute-Conserving Well Specs & Hardware Target (`HalInstr`) -/

inductive CargoFragility where
  | robustBuffer
  | proteinComplex
  | fragileGenomicOrCell
  deriving DecidableEq, Repr

def CargoFragility.maxShear : CargoFragility → Int
  | .robustBuffer         => 3000
  | .proteinComplex       => 600
  | .fragileGenomicOrCell => 350

/-- Initial well specification with exact nanoliter (`nL`) volumes and scaled femtomole (`fmol`)
    non-volatile solute mass. -/
structure FuzzyWellSpec where
  wellId         : Nat
  name           : String
  initVolNl      : Int
  deadVolNl      : Int
  capVolNl       : Int
  initSoluteFmol : Int := 0
  sealed         : Bool := false
  fragility      : CargoFragility := .robustBuffer
  deriving DecidableEq, Repr

inductive FuzzyStep where
  | transfer (src dst : Nat) (volNl : FuzzyVal) (pipTolNl : Int := 0)
             (lagS : FuzzyVal := FuzzyVal.crisp 0) (maxQuenchLagS : Option Int := none)
  | seal (wellId : Nat)
  | incubate (wellId : Nat) (tempDeciC : FuzzyVal) (durS : FuzzyVal) (evapNlPerHour : Int := 1500)
  | agitate (wellId : Nat) (shearRate : FuzzyVal) (strokes : FuzzyVal)
  | observeUntil (wellId : Nat) (phenomenon : String) (sensorId : String)
                 (windowS : FuzzyVal) (hardCutoffS : Int) (quenchWellId : Option Nat := none)
  deriving DecidableEq, Repr

structure FuzzyProgram where
  name  : String
  wells : List FuzzyWellSpec
  steps : List FuzzyStep
  deriving DecidableEq, Repr

structure WorkcellCapabilities where
  availableSensors : List String := []
  humanWatchpoint  : Bool := false
  deriving DecidableEq, Repr

inductive HalInstr where
  | halTransfer (src dst : Nat) (volNl : Int) (maxLagS : Int)
  | halSeal (wellId : Nat)
  | halIncubate (wellId : Nat) (tempDeciC : Int) (durS : Int)
  | halAgitate (wellId : Nat) (shearRate : Int) (strokes : Int)
  | halSensorGuardedWait (wellId : Nat) (phenomenon sensorId : String)
                         (minS optLoS optHiS hardCutoffS : Int)
  deriving DecidableEq, Repr

/-! ## 3. Solute-Conserving Abstract `α`-Cut Transformer & Concrete Trajectory Enclosure -/

/-- Coupled volume (`nL`) and non-volatile solute (`fmol`) abstract well state. -/
structure AbstractWellState where
  volNl      : Interval
  soluteFmol : Interval
  deadVolNl  : Int
  capVolNl   : Int
  sealed     : Bool
  fragility  : CargoFragility
  deriving DecidableEq, Repr

def initAbstractState (w : FuzzyWellSpec) : AbstractWellState :=
  { volNl := { lo := w.initVolNl, hi := w.initVolNl }
    soluteFmol := { lo := w.initSoluteFmol, hi := w.initSoluteFmol }
    deadVolNl := w.deadVolNl
    capVolNl := w.capVolNl
    sealed := w.sealed
    fragility := w.fragility }

def lookupFuzzyWell (st : List (Nat × AbstractWellState)) (wid : Nat) : Option AbstractWellState :=
  (st.find? (fun p => p.1 == wid)).map Prod.snd

def updateFuzzyWell (st : List (Nat × AbstractWellState)) (wid : Nat) (ws : AbstractWellState) :
    List (Nat × AbstractWellState) :=
  st.map (fun p => if p.1 == wid then (wid, ws) else p)

def evapInterval (sealed : Bool) (evapNlPerHour : Int) (durIv : Interval) : Interval :=
  if sealed || evapNlPerHour ≤ 0 then
    { lo := 0, hi := 0 }
  else
    { lo := (evapNlPerHour * max 0 durIv.lo) / 3600
      hi := (evapNlPerHour * max 0 durIv.hi + 3599) / 3600 }

theorem evapInterval_sound (sealed : Bool) (rate t : Int) (durIv : Interval)
    (ht0 : 0 ≤ t) (ht : durIv.mem t) :
    (evapInterval sealed rate durIv).mem
      (if sealed || rate ≤ 0 then 0 else (rate * t) / 3600) := by
  unfold evapInterval
  by_cases hcond : (sealed || decide (rate ≤ 0)) = true
  · simp [hcond, Interval.mem]
  · simp [hcond, Interval.mem]
    simp only [Bool.or_eq_true, decide_eq_true_eq, not_or] at hcond
    have hrate : 0 ≤ rate := by omega
    simp only [Interval.mem] at ht
    have hlo_t : max 0 durIv.lo ≤ t := by omega
    have hhi_t : t ≤ max 0 durIv.hi := by omega
    have hm1 : rate * max 0 durIv.lo ≤ rate * t :=
      Int.mul_le_mul_of_nonneg_left hlo_t hrate
    have hm2_base : rate * t ≤ rate * max 0 durIv.hi :=
      Int.mul_le_mul_of_nonneg_left hhi_t hrate
    have hm2 : rate * t ≤ rate * max 0 durIv.hi + 3599 := by omega
    exact ⟨Int.ediv_le_ediv (by decide) hm1, Int.ediv_le_ediv (by decide) hm2⟩

/-- Conservative outward-rounded femtomole solute interval transferred when effective volume
    `effVol` is aspirated from a homogeneous source well with `(srcVol, srcSol)`:
    `lo = floor((max(0, srcSol.lo) * max(0, effVol.lo)) / srcVol.hi)`
    `hi = ceil((max(0, srcSol.hi) * max(0, effVol.hi)) / srcVol.lo)`. -/
def movedSoluteInterval (srcVol srcSol effVol : Interval) : Interval :=
  if srcVol.lo == 0 || srcVol.hi == 0 || srcVol.lo < 0 || srcVol.hi < 0 ||
     srcSol.hi ≤ 0 || effVol.hi ≤ 0 then
    { lo := 0, hi := 0 }
  else
    let numLo := max 0 srcSol.lo * max 0 effVol.lo
    let numHi := max 0 srcSol.hi * max 0 effVol.hi
    { lo := (numLo + 0) / srcVol.hi
      hi := (numHi + srcVol.lo - 1) / srcVol.lo }

/-- Every concrete proportional femtomole transfer `(sSrc * vAct) / vSrc` lies inside
    `movedSoluteInterval srcVol srcSol effVol`. -/
theorem movedSoluteInterval_sound
    (srcVol srcSol effVol : Interval)
    {vSrc sSrc vAct : Int}
    (hvPos : 0 < srcVol.lo)
    (hvMem : srcVol.mem vSrc)
    (hsNonneg : 0 ≤ sSrc) (hsMem : srcSol.mem sSrc)
    (haNonneg : 0 ≤ vAct) (haMem : effVol.mem vAct) :
    (movedSoluteInterval srcVol srcSol effVol).mem ((sSrc * vAct) / vSrc) := by
  simp only [Interval.mem] at hvMem hsMem haMem
  have hvSrcPos : 0 < vSrc := by omega
  have hvHiPos : 0 < srcVol.hi := by omega
  unfold movedSoluteInterval
  by_cases hzero : (srcVol.lo == 0 || srcVol.hi == 0 || decide (srcVol.lo < 0) ||
                    decide (srcVol.hi < 0) || decide (srcSol.hi ≤ 0) || decide (effVol.hi ≤ 0)) = true
  · simp [hzero, Interval.mem]
    simp only [Bool.or_eq_true, beq_iff_eq, decide_eq_true_eq] at hzero
    have hprodZero : sSrc * vAct = 0 := by
      rcases hzero with ((((h1 | h2) | h3) | h4) | h5) | h6
      · omega
      · omega
      · omega
      · omega
      · have hs0 : sSrc = 0 := by omega
        simp [hs0]
      · have ha0 : vAct = 0 := by omega
        simp [ha0]
    simp [hprodZero, Int.zero_ediv]
  · simp [hzero, Interval.mem]
    have hlo1 : max 0 srcSol.lo ≤ sSrc := by omega
    have hlo2 : max 0 effVol.lo ≤ vAct := by omega
    have hhi1 : sSrc ≤ max 0 srcSol.hi := by omega
    have hhi2 : vAct ≤ max 0 effVol.hi := by omega
    have hnumLo_le : max 0 srcSol.lo * max 0 effVol.lo ≤ sSrc * vAct := by
      have hm1 : max 0 srcSol.lo * max 0 effVol.lo ≤ max 0 srcSol.lo * vAct :=
        Int.mul_le_mul_of_nonneg_left hlo2 (by omega)
      have hm2 : max 0 srcSol.lo * vAct ≤ sSrc * vAct :=
        Int.mul_le_mul_of_nonneg_right hlo1 haNonneg
      omega
    have hnumHi_ge : sSrc * vAct ≤ max 0 srcSol.hi * max 0 effVol.hi := by
      have hm1 : sSrc * vAct ≤ sSrc * max 0 effVol.hi :=
        Int.mul_le_mul_of_nonneg_left hhi2 hsNonneg
      have hm2 : sSrc * max 0 effVol.hi ≤ max 0 srcSol.hi * max 0 effVol.hi :=
        Int.mul_le_mul_of_nonneg_right hhi1 (by omega)
      omega
    -- Lower bound: `(numLo / srcVol.hi) ≤ (sSrc * vAct) / vSrc`
    let numLo := max 0 srcSol.lo * max 0 effVol.lo
    have hnumLo_nn : 0 ≤ numLo := Int.mul_nonneg (by omega) (by omega)
    have hq_nn : 0 ≤ numLo / srcVol.hi := by
      have hz := Int.ediv_le_ediv hvHiPos hnumLo_nn
      rwa [Int.zero_ediv] at hz
    have hmod1 : 0 ≤ numLo % srcVol.hi := Int.emod_nonneg numLo (by omega)
    have hdm1 : srcVol.hi * (numLo / srcVol.hi) + numLo % srcVol.hi = numLo :=
      Int.mul_ediv_add_emod numLo srcVol.hi
    have hq_hi : (numLo / srcVol.hi) * srcVol.hi ≤ numLo := by
      have hcomm : (numLo / srcVol.hi) * srcVol.hi = srcVol.hi * (numLo / srcVol.hi) :=
        Int.mul_comm _ _
      omega
    have hq_v : (numLo / srcVol.hi) * vSrc ≤ sSrc * vAct := by
      have hstep : (numLo / srcVol.hi) * vSrc ≤ (numLo / srcVol.hi) * srcVol.hi :=
        Int.mul_le_mul_of_nonneg_left hvMem.2 hq_nn
      omega
    have hLower : numLo / srcVol.hi ≤ (sSrc * vAct) / vSrc := by
      have hdiv := Int.ediv_le_ediv hvSrcPos hq_v
      rwa [Int.mul_ediv_cancel (numLo / srcVol.hi) (by omega)] at hdiv
    -- Upper bound: `(sSrc * vAct) / vSrc ≤ (numHi + srcVol.lo - 1) / srcVol.lo`
    let p := (sSrc * vAct) / vSrc
    have hprod_nn : 0 ≤ sSrc * vAct := Int.mul_nonneg hsNonneg haNonneg
    have hp_nn : 0 ≤ p := by
      have hz := Int.ediv_le_ediv hvSrcPos hprod_nn
      rwa [Int.zero_ediv] at hz
    have hmod2 : 0 ≤ (sSrc * vAct) % vSrc := Int.emod_nonneg (sSrc * vAct) (by omega)
    have hdm2 : vSrc * p + (sSrc * vAct) % vSrc = sSrc * vAct :=
      Int.mul_ediv_add_emod (sSrc * vAct) vSrc
    have hp_v : p * vSrc ≤ sSrc * vAct := by
      have hcomm : p * vSrc = vSrc * p := Int.mul_comm _ _
      omega
    have hp_lo : p * srcVol.lo ≤ max 0 srcSol.hi * max 0 effVol.hi + srcVol.lo - 1 := by
      have hstep : p * srcVol.lo ≤ p * vSrc :=
        Int.mul_le_mul_of_nonneg_left hvMem.1 hp_nn
      omega
    have hUpper : p ≤ (max 0 srcSol.hi * max 0 effVol.hi + srcVol.lo - 1) / srcVol.lo := by
      have hdiv := Int.ediv_le_ediv hvPos hp_lo
      rwa [Int.mul_ediv_cancel p (by omega)] at hdiv
    exact ⟨hLower, hUpper⟩

/-- Pure pairwise transfer abstract transformer propagating both volume (`nL`) and
    scaled femtomole solute (`fmol`) intervals. -/
def evalTransferPair (alphaPermille : Nat) (wsSrc wsDst : AbstractWellState)
    (src dst : Nat) (vol : FuzzyVal) (pipTol : Int)
    (lag : FuzzyVal) (maxLagOpt : Option Int) :
    Except String (AbstractWellState × AbstractWellState) :=
  if !vol.wfB || !lag.wfB then
    .error s!"malformed fuzzy trapezoid on transfer({src}->{dst})"
  else if wsSrc.sealed || wsDst.sealed then
    .error s!"cannot transfer across sealed well ({src}->{dst})"
  else
    let tol := max 0 pipTol
    let baseIv := vol.alphaCut alphaPermille
    let effIv : Interval := { lo := baseIv.lo - tol, hi := baseIv.hi + tol }
    let newSrcVol := wsSrc.volNl.sub effIv
    let newDstVol := wsDst.volNl.add effIv
    if effIv.lo ≤ 0 then
      .error s!"non-positive transfer lower bound {effIv.lo} nL ({vol.label})"
    else if newSrcVol.lo < wsSrc.deadVolNl then
      .error s!"source well {src} dead-volume underflow at α={alphaPermille}‰: min remaining {newSrcVol.lo} nL < deadVol {wsSrc.deadVolNl} nL ({vol.label})"
    else if newDstVol.hi > wsDst.capVolNl then
      .error s!"dest well {dst} capacity overflow at α={alphaPermille}‰: max volume {newDstVol.hi} nL > cap {wsDst.capVolNl} nL ({vol.label})"
    else
      let movedSol := movedSoluteInterval wsSrc.volNl wsSrc.soluteFmol effIv
      let newSrcSol := clampNonnegInterval (wsSrc.soluteFmol.sub movedSol)
      let newDstSol := wsDst.soluteFmol.add movedSol
      let nextPair :=
        ({ wsSrc with volNl := newSrcVol, soluteFmol := newSrcSol },
         { wsDst with volNl := newDstVol, soluteFmol := newDstSol })
      match maxLagOpt with
      | some maxLag =>
        if (lag.alphaCut alphaPermille).hi > maxLag then
          .error s!"quench/transfer lag {(lag.alphaCut alphaPermille).hi}s exceeds deadline {maxLag}s at α={alphaPermille}‰ ({lag.label})"
        else
          .ok nextPair
      | none =>
        .ok nextPair

/-- Evaluate one `FuzzyStep` at confidence level `alphaPermille ∈ [0, 1000]‰`. -/
def stepAtAlpha (alphaPermille : Nat) (caps : WorkcellCapabilities)
    (st : List (Nat × AbstractWellState)) (step : FuzzyStep) :
    Except String (List (Nat × AbstractWellState)) := do
  match step with
  | .transfer src dst vol pipTol lag maxLagOpt =>
    if src == dst then
      throw s!"self-transfer on well {src} is disallowed"
    let some wsSrc := lookupFuzzyWell st src | throw s!"undeclared source well {src}"
    let some wsDst := lookupFuzzyWell st dst | throw s!"undeclared dest well {dst}"
    let (wsSrc', wsDst') ← evalTransferPair alphaPermille wsSrc wsDst src dst vol pipTol lag maxLagOpt
    let st1 := updateFuzzyWell st src wsSrc'
    pure (updateFuzzyWell st1 dst wsDst')

  | .seal wid =>
    let some ws := lookupFuzzyWell st wid | throw s!"undeclared well {wid}"
    pure (updateFuzzyWell st wid { ws with sealed := true })

  | .incubate wid temp dur evapRate =>
    if !temp.wfB || !dur.wfB then
      throw s!"malformed fuzzy trapezoid on incubate(well={wid})"
    let some ws := lookupFuzzyWell st wid | throw s!"undeclared well {wid}"
    let tempIv := temp.alphaCut alphaPermille
    let durIv := dur.alphaCut alphaPermille
    if tempIv.hi ≥ 800 && !ws.sealed then
      throw s!"high-temperature incubation ({tempIv.hi} deci-°C >= 80.0°C) requires sealed container on well {wid}"
    let evapIv := evapInterval ws.sealed evapRate durIv
    let newVol := ws.volNl.sub evapIv
    if newVol.lo < ws.deadVolNl then
      throw s!"evaporation underflow on well {wid} at α={alphaPermille}‰ ({dur.label} @ {temp.label}): post-evap min {newVol.lo} nL < deadVol {ws.deadVolNl} nL"
    -- Non-volatile solute femtomoles `ws.soluteFmol` are strictly conserved under solvent evaporation.
    pure (updateFuzzyWell st wid { ws with volNl := newVol })

  | .agitate wid shear strokes =>
    if !shear.wfB || !strokes.wfB then
      throw s!"malformed fuzzy trapezoid on agitate(well={wid})"
    let some ws := lookupFuzzyWell st wid | throw s!"undeclared well {wid}"
    let shearIv := shear.alphaCut alphaPermille
    let strokeIv := strokes.alphaCut alphaPermille
    if shearIv.hi > ws.fragility.maxShear then
      throw s!"shear damage on well {wid} at α={alphaPermille}‰ ({shear.label}): max shear {shearIv.hi} s⁻¹ > cargo limit {ws.fragility.maxShear} s⁻¹"
    if strokeIv.lo < 3 then
      throw s!"insufficient mixing homogenization strokes on well {wid}: min strokes {strokeIv.lo} < 3 ({strokes.label})"
    pure st

  | .observeUntil wid phenom sensorId win hardCutoff _ =>
    if !win.wfB then
      throw s!"malformed fuzzy window on observeUntil({phenom})"
    let some _ := lookupFuzzyWell st wid | throw s!"undeclared well {wid}"
    let hasSensor := caps.availableSensors.any (fun s => s == sensorId)
    if !hasSensor && !caps.humanWatchpoint then
      throw s!"epistemic modal obligation undischarged: phenomenon '{phenom}' requires live sensor '{sensorId}' or humanWatchpoint"
    let winIv := win.alphaCut alphaPermille
    if winIv.hi > hardCutoff then
      throw s!"fuzzy observation tail {winIv.hi}s exceeds chemical degradation hard cutoff {hardCutoff}s at α={alphaPermille}‰ ({win.label})"
    pure st

def runAtAlpha (alphaPermille : Nat) (caps : WorkcellCapabilities) (prog : FuzzyProgram) :
    Except String (List (Nat × AbstractWellState)) := do
  for w in prog.wells do
    if !(0 ≤ w.deadVolNl && w.deadVolNl ≤ w.initVolNl && w.initVolNl ≤ w.capVolNl && 0 ≤ w.initSoluteFmol) then
      throw s!"invalid initial well bounds on {w.name}"
  let initSt := prog.wells.map (fun w => (w.wellId, initAbstractState w))
  prog.steps.foldlM (stepAtAlpha alphaPermille caps) initSt

/-! ## 4. Dual Possibility (`Π`) / Necessity (`N`) Decision Lattice & `α*` Binary Search -/

/-- Four-valued compilation verdict of the `FuzzyLabIR` verifier & lowering engine. -/
inductive FuzzyVerdict where
  | necessarilySafe (hal : List HalInstr) (schedulingSlackS : Int)
  | coreSafeNeedsNarrowing (alphaStarPermille : Nat) (tailHazard : String) (narrowedHal : List HalInstr)
  | epistemicSensorRequired (reason : String)
  | necessarilyUnsafe (reason : String)
  deriving DecidableEq, Repr

def totalSchedulingSlackS (steps : List FuzzyStep) : Int :=
  steps.foldl (fun acc s =>
    match s with
    | .incubate _ _ dur _ => acc + (dur.suppHi - dur.suppLo)
    | .observeUntil _ _ _ win _ _ => acc + (win.suppHi - win.suppLo)
    | _ => acc) 0

/-- Narrow a `FuzzyVal`'s outer support to its `α`-cut (`α ∈ [0, 1000]‰`) while preserving its `1`-cut core.
    Malformed/contradictory trapezoids (`wfB = false`) are preserved unchanged so narrowing never masks errors. -/
def clampFuzzyToAlpha (alphaPermille : Nat) (q : FuzzyVal) : FuzzyVal :=
  if !q.wfB then
    q
  else
    let iv := q.alphaCut alphaPermille
    { suppLo := min iv.lo q.coreLo
      coreLo := q.coreLo
      coreHi := q.coreHi
      suppHi := max iv.hi q.coreHi
      label := q.label ++ s!"[narrowed->α={min alphaPermille 1000}‰]" }

/-- Narrow a `FuzzyStep` to confidence level `alphaPermille`, preserving irreducible hardware `pipTolNl`. -/
def narrowStepToAlpha (alphaPermille : Nat) : FuzzyStep → FuzzyStep
  | .transfer s d v tol lag ml =>
      .transfer s d (clampFuzzyToAlpha alphaPermille v) tol (clampFuzzyToAlpha alphaPermille lag) ml
  | .seal w => .seal w
  | .incubate w t d ev =>
      .incubate w (clampFuzzyToAlpha alphaPermille t) (clampFuzzyToAlpha alphaPermille d) ev
  | .agitate w sh st =>
      .agitate w (clampFuzzyToAlpha alphaPermille sh) (clampFuzzyToAlpha alphaPermille st)
  | .observeUntil w ph sid win hc q =>
      .observeUntil w ph sid (clampFuzzyToAlpha alphaPermille win) hc q

def narrowProgramToAlpha (alphaPermille : Nat) (prog : FuzzyProgram) : FuzzyProgram :=
  { prog with name := prog.name ++ s!" [α={min alphaPermille 1000}‰-Narrowed]"
              steps := prog.steps.map (narrowStepToAlpha alphaPermille) }

def clampFuzzyToCore (q : FuzzyVal) : FuzzyVal :=
  if !q.wfB then
    q
  else
    { suppLo := q.coreLo, coreLo := q.coreLo, coreHi := q.coreHi, suppHi := q.coreHi,
      label := q.label ++ "[narrowed->core]" }

def narrowStepToCore : FuzzyStep → FuzzyStep
  | .transfer s d v tol lag ml =>
      .transfer s d (clampFuzzyToCore v) tol (clampFuzzyToCore lag) ml
  | .seal w => .seal w
  | .incubate w t d ev => .incubate w (clampFuzzyToCore t) (clampFuzzyToCore d) ev
  | .agitate w sh st => .agitate w (clampFuzzyToCore sh) (clampFuzzyToCore st)
  | .observeUntil w ph sid win hc q =>
      .observeUntil w ph sid (clampFuzzyToCore win) hc q

def narrowProgramToCore (prog : FuzzyProgram) : FuzzyProgram :=
  { prog with name := prog.name ++ " [Core-Narrowed]",
              steps := prog.steps.map narrowStepToCore }

def isProgramSafeAtAlpha (alphaPermille : Nat) (caps : WorkcellCapabilities) (prog : FuzzyProgram) : Bool :=
  match runAtAlpha 0 caps (narrowProgramToAlpha alphaPermille prog) with
  | .ok _ => true
  | .error _ => false

private def bsearchMinSafeAlpha (caps : WorkcellCapabilities) (prog : FuzzyProgram)
    (lo hi : Nat) : Nat → Nat
  | 0 => hi
  | fuel + 1 =>
    if hi ≤ lo then
      hi
    else
      let mid := (lo + hi) / 2
      if isProgramSafeAtAlpha mid caps prog then
        bsearchMinSafeAlpha caps prog lo mid fuel
      else
        bsearchMinSafeAlpha caps prog (mid + 1) hi fuel

/-- Binary-search the minimal safe confidence cut `α* ∈ [0, 1000]` permille (`12` steps for `[0, 1000]`)
    such that `narrowProgramToAlpha α* prog` passes full `0`-cut verification (`N = 1 - α*/1000`). -/
def findMinSafeAlphaPermille (caps : WorkcellCapabilities) (prog : FuzzyProgram) : Option Nat :=
  if !(isProgramSafeAtAlpha 1000 caps prog) then
    none
  else if isProgramSafeAtAlpha 0 caps prog then
    some 0
  else
    let candidate := bsearchMinSafeAlpha caps prog 0 1000 12
    if candidate ≤ 1000 && isProgramSafeAtAlpha candidate caps prog then
      some candidate
    else
      some 1000

def lowerStepToHal : FuzzyStep → HalInstr
  | .transfer s d v _ lag ml =>
      .halTransfer s d v.defuzzCore (ml.getD lag.suppHi)
  | .seal w => .halSeal w
  | .incubate w t d _ => .halIncubate w t.defuzzCore d.defuzzCore
  | .agitate w sh st => .halAgitate w sh.defuzzCore st.defuzzCore
  | .observeUntil w ph sid win hc _ =>
      .halSensorGuardedWait w ph sid win.suppLo win.coreLo win.coreHi hc

def lowerProgramToHal (prog : FuzzyProgram) : List HalInstr :=
  prog.steps.map lowerStepToHal

def findMissingSensorOnStep (caps : WorkcellCapabilities) : FuzzyStep → Option String
  | .observeUntil _ phenom sensorId _ _ _ =>
    if !(caps.availableSensors.any (· == sensorId)) && !caps.humanWatchpoint then
      some s!"phenomenon '{phenom}' requires live sensor '{sensorId}' or humanWatchpoint"
    else none
  | _ => none

def findMissingSensor (caps : WorkcellCapabilities) (steps : List FuzzyStep) : Option String :=
  steps.findSome? (findMissingSensorOnStep caps)

/-- Top-level `FuzzyLabIR` verifier, `α*` diagnostic classifier, auto-narrower, and HAL compiler. -/
def compileAndVerifyFuzzyIR (caps : WorkcellCapabilities) (prog : FuzzyProgram) : FuzzyVerdict :=
  match findMissingSensor caps prog.steps with
  | some msg => .epistemicSensorRequired msg
  | none =>
    match runAtAlpha 0 caps prog with
    | .ok _ =>
        .necessarilySafe (lowerProgramToHal prog) (totalSchedulingSlackS prog.steps)
    | .error supportErr =>
        match runAtAlpha 0 caps (narrowProgramToCore prog) with
        | .ok _ =>
            let alphaStar := (findMinSafeAlphaPermille caps prog).getD 1000
            .coreSafeNeedsNarrowing alphaStar supportErr (lowerProgramToHal (narrowProgramToCore prog))
        | .error coreErr => .necessarilyUnsafe coreErr

/-! ## 5. Machine-Checked Soundness Meta-Theorems (`0 sorry`, `0` custom axioms) -/

theorem findMissingSensor_some_of_mem
    (caps : WorkcellCapabilities) (steps : List FuzzyStep)
    {wid : Nat} {phenom sensorId : String} {win : FuzzyVal} {hc : Int} {qw : Option Nat}
    (hmem : FuzzyStep.observeUntil wid phenom sensorId win hc qw ∈ steps)
    (hnoSens : caps.availableSensors.any (· == sensorId) = false)
    (hnoHum : caps.humanWatchpoint = false) :
    ∃ msg, findMissingSensor caps steps = some msg := by
  unfold findMissingSensor
  induction steps with
  | nil => cases hmem
  | cons hd tl ih =>
    simp only [List.findSome?_cons]
    cases hhd : findMissingSensorOnStep caps hd with
    | some v => exact ⟨v, rfl⟩
    | none =>
      cases hmem with
      | head _ =>
        simp [findMissingSensorOnStep, hnoSens, hnoHum] at hhd
      | tail _ htl => exact ih htl

/-- Meta-Theorem 1 (Epistemic Firewall): Any protocol containing an open-world phenomenon
    (`observeUntil`) without a matching physical sensor or human watchpoint NEVER compiles
    to `.necessarilySafe` or `.coreSafeNeedsNarrowing` open-loop hardware instructions. -/
theorem undischarged_phenomenon_blocks_compilation
    (caps : WorkcellCapabilities) (prog : FuzzyProgram)
    {wid : Nat} {phenom sensorId : String} {win : FuzzyVal} {hc : Int} {qw : Option Nat}
    (hmem : FuzzyStep.observeUntil wid phenom sensorId win hc qw ∈ prog.steps)
    (hnoSens : caps.availableSensors.any (· == sensorId) = false)
    (hnoHum : caps.humanWatchpoint = false) :
    ∃ msg, compileAndVerifyFuzzyIR caps prog = .epistemicSensorRequired msg := by
  unfold compileAndVerifyFuzzyIR
  rcases findMissingSensor_some_of_mem caps prog.steps hmem hnoSens hnoHum with ⟨msg, hfind⟩
  rw [hfind]
  exact ⟨msg, rfl⟩

/-- Meta-Theorem 2 (`0`-Cut Necessity Soundness): Whenever `compileAndVerifyFuzzyIR` returns
    `.necessarilySafe`, the full `0`-cut support abstract interpreter `runAtAlpha 0` succeeded. -/
theorem necessarilySafe_implies_support_verified
    (caps : WorkcellCapabilities) (prog : FuzzyProgram) {hal : List HalInstr} {slack : Int}
    (hok : compileAndVerifyFuzzyIR caps prog = .necessarilySafe hal slack) :
    (∃ stEnd, runAtAlpha 0 caps prog = .ok stEnd) ∧ hal = lowerProgramToHal prog := by
  unfold compileAndVerifyFuzzyIR at hok
  cases hms : findMissingSensor caps prog.steps with
  | some msg => rw [hms] at hok; contradiction
  | none =>
    rw [hms] at hok
    cases hrun : runAtAlpha 0 caps prog with
    | ok stEnd =>
      rw [hrun] at hok
      injection hok with hhal _
      exact ⟨⟨stEnd, rfl⟩, hhal.symm⟩
    | error e =>
      rw [hrun] at hok
      cases hnar : runAtAlpha 0 caps (narrowProgramToCore prog) <;>
        (rw [hnar] at hok; contradiction)

/-- Meta-Theorem 3 (Core Auto-Narrowing Soundness): Whenever `compileAndVerifyFuzzyIR` returns
    `.coreSafeNeedsNarrowing`, the narrowed program (`narrowProgramToCore prog`) provably passes
    full `0`-cut verification (`N(Safe) = 1` on the narrowed envelope) and emits its exact HAL. -/
theorem coreSafeNarrowing_implies_narrowed_support_verified
    (caps : WorkcellCapabilities) (prog : FuzzyProgram)
    {alphaStar : Nat} {err : String} {hal : List HalInstr}
    (hok : compileAndVerifyFuzzyIR caps prog = .coreSafeNeedsNarrowing alphaStar err hal) :
    (∃ stEnd, runAtAlpha 0 caps (narrowProgramToCore prog) = .ok stEnd) ∧
    hal = lowerProgramToHal (narrowProgramToCore prog) := by
  unfold compileAndVerifyFuzzyIR at hok
  cases hms : findMissingSensor caps prog.steps with
  | some msg => rw [hms] at hok; contradiction
  | none =>
    rw [hms] at hok
    cases hrun : runAtAlpha 0 caps prog with
    | ok stEnd => rw [hrun] at hok; contradiction
    | error e =>
      rw [hrun] at hok
      cases hnar : runAtAlpha 0 caps (narrowProgramToCore prog) with
      | ok stNar =>
        rw [hnar] at hok
        injection hok with _ _ hhal
        exact ⟨⟨stNar, rfl⟩, hhal.symm⟩
      | error e2 =>
        rw [hnar] at hok; contradiction

/-- Meta-Theorem 4 (`α*` Binary-Search Narrowing Soundness): Whenever `findMinSafeAlphaPermille`
    returns `some alphaStar`, `alphaStar ≤ 1000` and `narrowProgramToAlpha alphaStar prog`
    passes full `0`-cut verification. -/
theorem findMinSafeAlphaPermille_sound
    (caps : WorkcellCapabilities) (prog : FuzzyProgram) {alphaStar : Nat}
    (hfound : findMinSafeAlphaPermille caps prog = some alphaStar) :
    alphaStar ≤ 1000 ∧
    ∃ stEnd, runAtAlpha 0 caps (narrowProgramToAlpha alphaStar prog) = .ok stEnd := by
  unfold findMinSafeAlphaPermille at hfound
  by_cases h1000 : isProgramSafeAtAlpha 1000 caps prog = true
  · simp only [h1000, Bool.not_true, Bool.false_eq_true, ↓reduceIte] at hfound
    by_cases h0 : isProgramSafeAtAlpha 0 caps prog = true
    · simp only [h0, ↓reduceIte, Option.some.injEq] at hfound
      subst hfound
      unfold isProgramSafeAtAlpha at h0
      cases hrun : runAtAlpha 0 caps (narrowProgramToAlpha 0 prog) with
      | ok stEnd => exact ⟨by decide, ⟨stEnd, rfl⟩⟩
      | error e => rw [hrun] at h0; contradiction
    · simp only [h0, Bool.false_eq_true, ↓reduceIte] at hfound
      split at hfound
      · rename_i hcand
        injection hfound with heq
        simp only [Bool.and_eq_true, decide_eq_true_eq] at hcand
        rcases hcand with ⟨hle, hsafe⟩
        rw [heq] at hle hsafe
        unfold isProgramSafeAtAlpha at hsafe
        cases hrun : runAtAlpha 0 caps (narrowProgramToAlpha alphaStar prog) with
        | ok stEnd => exact ⟨hle, ⟨stEnd, rfl⟩⟩
        | error e => rw [hrun] at hsafe; contradiction
      · injection hfound with heq
        subst heq
        unfold isProgramSafeAtAlpha at h1000
        cases hrun : runAtAlpha 0 caps (narrowProgramToAlpha 1000 prog) with
        | ok stEnd => exact ⟨by decide, ⟨stEnd, rfl⟩⟩
        | error e => rw [hrun] at h1000; contradiction
  · simp [h1000] at hfound

/-- Meta-Theorem 5 (Single-Step Transfer Concrete Volume & Femtomole Solute Soundness):
    For ANY concrete transfer realization `vAct = vNom + deltaPip` with `vNom ∈ [vol]_α` and
    `|deltaPip| ≤ pipTol`, if `evalTransferPair α` succeeds, then:
    1. Concrete source remaining volume satisfies `deadVolNl ≤ srcConcrete - vAct`,
    2. Concrete destination volume satisfies `dstConcrete + vAct ≤ capVolNl`, and
    3. Both concrete post-transfer volumes and proportional femtomole solute masses
       `srcSolConcrete - (srcSolConcrete * vAct) / srcConcrete` and
       `dstSolConcrete + (srcSolConcrete * vAct) / srcConcrete` lie inside `outPair`'s
       abstract `volNl` and `soluteFmol` intervals! -/
theorem concrete_transfer_safe_of_evalTransferPair
    (alpha : Nat) (wsSrc wsDst : AbstractWellState)
    (src dst : Nat) (vol : FuzzyVal) (pipTol : Int)
    (lag : FuzzyVal) (maxLagOpt : Option Int)
    (outPair : AbstractWellState × AbstractWellState)
    (hdeadNonneg : 0 ≤ wsSrc.deadVolNl)
    (hpipNonneg : 0 ≤ pipTol)
    (heval : evalTransferPair alpha wsSrc wsDst src dst vol pipTol lag maxLagOpt = .ok outPair)
    {srcConcrete dstConcrete srcSolConcrete dstSolConcrete vNom deltaPip : Int}
    (hsrc : wsSrc.volNl.mem srcConcrete)
    (hdst : wsDst.volNl.mem dstConcrete)
    (hsrcSolNonneg : 0 ≤ srcSolConcrete)
    (hsrcSol : wsSrc.soluteFmol.mem srcSolConcrete)
    (hdstSol : wsDst.soluteFmol.mem dstSolConcrete)
    (hv : (vol.alphaCut alpha).mem vNom)
    (hdelta : -pipTol ≤ deltaPip ∧ deltaPip ≤ pipTol) :
    let vAct := vNom + deltaPip
    let movedSolConcrete := (srcSolConcrete * vAct) / srcConcrete
    wsSrc.deadVolNl ≤ srcConcrete - vAct ∧
    dstConcrete + vAct ≤ wsDst.capVolNl ∧
    outPair.1.volNl.mem (srcConcrete - vAct) ∧
    outPair.2.volNl.mem (dstConcrete + vAct) ∧
    outPair.1.soluteFmol.mem (srcSolConcrete - movedSolConcrete) ∧
    outPair.2.soluteFmol.mem (dstSolConcrete + movedSolConcrete) := by
  unfold evalTransferPair at heval
  dsimp only [] at heval
  split at heval
  · contradiction
  · split at heval
    · contradiction
    · split at heval
      · contradiction
      · split at heval
        · contradiction
        · split at heval
          · contradiction
          · rename_i hwf hseal hpos hdead hcap
            have hpair :
                outPair =
                  ({ wsSrc with
                     volNl := wsSrc.volNl.sub { lo := (vol.alphaCut alpha).lo - max 0 pipTol,
                                                hi := (vol.alphaCut alpha).hi + max 0 pipTol },
                     soluteFmol := clampNonnegInterval
                       (wsSrc.soluteFmol.sub
                         (movedSoluteInterval wsSrc.volNl wsSrc.soluteFmol
                           { lo := (vol.alphaCut alpha).lo - max 0 pipTol,
                             hi := (vol.alphaCut alpha).hi + max 0 pipTol })) },
                   { wsDst with
                     volNl := wsDst.volNl.add { lo := (vol.alphaCut alpha).lo - max 0 pipTol,
                                                hi := (vol.alphaCut alpha).hi + max 0 pipTol },
                     soluteFmol := wsDst.soluteFmol.add
                       (movedSoluteInterval wsSrc.volNl wsSrc.soluteFmol
                         { lo := (vol.alphaCut alpha).lo - max 0 pipTol,
                           hi := (vol.alphaCut alpha).hi + max 0 pipTol }) }) := by
              cases maxLagOpt with
              | none =>
                injection heval with h
                exact h.symm
              | some maxLag =>
                dsimp only [] at heval
                split at heval
                · contradiction
                · injection heval with h
                  exact h.symm
            rw [hpair]
            let effIv : Interval :=
              { lo := (vol.alphaCut alpha).lo - max 0 pipTol
                hi := (vol.alphaCut alpha).hi + max 0 pipTol }
            have htol : max 0 pipTol = pipTol := by omega
            have hvMem : Interval.mem (vNom + deltaPip) effIv := by
              simp only [effIv, Interval.mem] at hv ⊢
              omega
            have hvActPos : 0 < vNom + deltaPip := by
              simp only [effIv, Interval.mem] at hvMem
              omega
            have hsrcLoPos : 0 < wsSrc.volNl.lo := by
              simp only [Interval.sub, effIv, Interval.mem] at hdead hvMem
              omega
            have hmovedMem :
                (movedSoluteInterval wsSrc.volNl wsSrc.soluteFmol effIv).mem
                  ((srcSolConcrete * (vNom + deltaPip)) / srcConcrete) :=
              movedSoluteInterval_sound wsSrc.volNl wsSrc.soluteFmol effIv
                hsrcLoPos hsrc hsrcSolNonneg hsrcSol (by omega) hvMem
            have hvActLeSrc : vNom + deltaPip ≤ srcConcrete := by
              simp only [Interval.sub, effIv, Interval.mem] at hdead hvMem hsrc
              omega
            have hsrcPos : 0 < srcConcrete := by omega
            have hmovedLeSrcSol :
                (srcSolConcrete * (vNom + deltaPip)) / srcConcrete ≤ srcSolConcrete := by
              have hmul : srcSolConcrete * (vNom + deltaPip) ≤ srcSolConcrete * srcConcrete :=
                Int.mul_le_mul_of_nonneg_left hvActLeSrc hsrcSolNonneg
              have hdiv := Int.ediv_le_ediv hsrcPos hmul
              rwa [Int.mul_ediv_cancel srcSolConcrete (by omega)] at hdiv
            simp only [clampNonnegInterval, Interval.sub, Interval.add, Interval.mem, effIv] at hsrc hdst hsrcSol hdstSol hv hvMem hmovedMem hdead hcap ⊢
            refine ⟨by omega, by omega, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩, ⟨by omega, by omega⟩⟩

end AutoLabLean.FuzzyIR
