import AutoLabLean.FuzzyIR
/-!
# AutoLabLean.ProtocolDSL: Native Lean 4 Embedded Wet-Lab Protocol Language (`LabDSL`)

Provides hygienic Lean 4 custom syntax categories (`fuzzy_qty`, `lab_step`, `lab_protocol`)
and a grounded wet-lab fuzzy lexicon (`Lexicon`) so experimental protocols can be authored
directly in `.lean` source files — or transpiled from Opentrons YAML/JSON, Chemputer XDL,
REHEARSAL JSON, and natural-language SOPs — without premature defuzzification.
-/

namespace AutoLabLean.FuzzyIR

/-! ## 1. Context-Aware Wet-Lab Fuzzy Lexicon -/

namespace Lexicon

/-- Ambient laboratory temperature: `[18.0 °C, 21.0 °C .. 24.0 °C, 27.0 °C]` (`0.1 °C` units). -/
def roomTemp : FuzzyVal :=
  { suppLo := 180, coreLo := 210, coreHi := 240, suppHi := 270, label := "~roomTemp" }

/-- Walk-in cold room / refrigerated chromatography cabinet: `[2.0 °C, 3.5 °C .. 5.0 °C, 8.0 °C]`. -/
def coldRoom : FuzzyVal :=
  { suppLo := 20, coreLo := 35, coreHi := 50, suppHi := 80, label := "~coldRoom" }

/-- Wet-ice bath incubation: `[0.0 °C, 0.0 °C .. 2.0 °C, 4.0 °C]`. -/
def onIce : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 20, suppHi := 40, label := "~onIce" }

/-- Mammalian / bacterial physiological incubator (`37 °C`): `[36.5 °C, 36.8 °C .. 37.2 °C, 37.5 °C]`. -/
def body37C : FuzzyVal :=
  { suppLo := 365, coreLo := 368, coreHi := 372, suppHi := 375, label := "~body37C" }

/-- Overnight incubation: `[8 h (28,800 s), 12 h (43,200 s) .. 14 h (50,400 s), 18 h (64,800 s)]`. -/
def overnight : FuzzyVal :=
  { suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight" }

/-- Brief aqueous rinse / gel wash (`WLP-106`): `[10 s, 20 s .. 45 s, 90 s]`. -/
def brieflyWash : FuzzyVal :=
  { suppLo := 10, coreLo := 20, coreHi := 45, suppHi := 90, label := "~brieflyWash" }

/-- Brief pellet air-drying (`WLP-103`): `[3 min (180 s), 10 min (600 s) .. 15 min (900 s), 20 min (1,200 s)]`. -/
def brieflyDry : FuzzyVal :=
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~brieflyDry" }

/-- Causal quench/developer handoff lag (`"immediately"`): `[0 s, 0 s .. 5 s, 15 s]`. -/
def immediately : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 5, suppHi := 15, label := "~immediately" }

/-- Slow dropwise reagent addition duration/lag (`"add dropwise"`): `[15 s, 30 s .. 90 s, 120 s]`. -/
def dropwise : FuzzyVal :=
  { suppLo := 15, coreLo := 30, coreHi := 90, suppHi := 120, label := "~dropwise" }

/-- Gentle wide-bore / low-shear inversion mixing (`s⁻¹`): `[40, 80 .. 160, 240]` (safe for genomic DNA & cells). -/
def gently : FuzzyVal :=
  { suppLo := 40, coreLo := 80, coreHi := 160, suppHi := 240, label := "~gently" }

/-- Standard thorough pipette/orbital mixing (`s⁻¹`): `[180, 300 .. 500, 750]`. -/
def mixWell : FuzzyVal :=
  { suppLo := 180, coreLo := 300, coreHi := 500, suppHi := 750, label := "~mixWell" }

/-- High-shear vigorous vortexing (`s⁻¹`): `[800, 1200 .. 1800, 2500]` (shears genomic DNA / fragile cells). -/
def vigorously : FuzzyVal :=
  { suppLo := 800, coreLo := 1200, coreHi := 1800, suppHi := 2500, label := "~vigorously" }

end Lexicon

theorem lexicon_entries_well_formed :
    Lexicon.roomTemp.wfB = true ∧
    Lexicon.coldRoom.wfB = true ∧
    Lexicon.onIce.wfB = true ∧
    Lexicon.body37C.wfB = true ∧
    Lexicon.overnight.wfB = true ∧
    Lexicon.brieflyWash.wfB = true ∧
    Lexicon.brieflyDry.wfB = true ∧
    Lexicon.immediately.wfB = true ∧
    Lexicon.dropwise.wfB = true ∧
    Lexicon.gently.wfB = true ∧
    Lexicon.mixWell.wfB = true ∧
    Lexicon.vigorously.wfB = true := by
  decide

/-! ## 2. Hygienic Scoped Syntax Categories & Macro Elaboration (`LabDSL`) -/

end AutoLabLean.FuzzyIR

namespace AutoLabLean.ProtocolDSL

open AutoLabLean.FuzzyIR

declare_syntax_cat fuzzy_qty
scoped syntax "crisp(" term ")"                                       : fuzzy_qty
scoped syntax "tol(" term:max "+-" term:max ")"                       : fuzzy_qty
scoped syntax "trap(" term "," term "," term "," term ";" str ")"     : fuzzy_qty
scoped syntax "meet(" fuzzy_qty "," fuzzy_qty ")"                     : fuzzy_qty
scoped syntax "(" fuzzy_qty " ⊓ " fuzzy_qty ")"                       : fuzzy_qty
scoped syntax "~" ident                                               : fuzzy_qty

scoped syntax "fqty%" fuzzy_qty : term

macro_rules
  | `(fqty% crisp($e))      => `(FuzzyVal.crisp $e)
  | `(fqty% tol($v +- $t))  => `(FuzzyVal.withTol $v $t)
  | `(fqty% trap($a, $b, $c, $d; $lbl)) =>
      `({ suppLo := $a, coreLo := $b, coreHi := $c, suppHi := $d, label := $lbl : FuzzyVal })
  | `(fqty% meet($q1:fuzzy_qty, $q2:fuzzy_qty)) =>
      `(FuzzyVal.meetOrContradict (fqty% $q1) (fqty% $q2))
  | `(fqty% ($q1:fuzzy_qty ⊓ $q2:fuzzy_qty)) =>
      `(FuzzyVal.meetOrContradict (fqty% $q1) (fqty% $q2))
  | `(fqty% ~roomTemp)      => `(Lexicon.roomTemp)
  | `(fqty% ~coldRoom)      => `(Lexicon.coldRoom)
  | `(fqty% ~onIce)         => `(Lexicon.onIce)
  | `(fqty% ~body37C)       => `(Lexicon.body37C)
  | `(fqty% ~overnight)     => `(Lexicon.overnight)
  | `(fqty% ~brieflyWash)   => `(Lexicon.brieflyWash)
  | `(fqty% ~brieflyDry)    => `(Lexicon.brieflyDry)
  | `(fqty% ~immediately)   => `(Lexicon.immediately)
  | `(fqty% ~dropwise)      => `(Lexicon.dropwise)
  | `(fqty% ~gently)        => `(Lexicon.gently)
  | `(fqty% ~mixWell)       => `(Lexicon.mixWell)
  | `(fqty% ~vigorously)    => `(Lexicon.vigorously)

declare_syntax_cat lab_step
scoped syntax "xfer" term:max "->" term:max "vol" fuzzy_qty "pipTol" term:max : lab_step
scoped syntax "xfer_quench" term:max "->" term:max "vol" fuzzy_qty "lag" fuzzy_qty "deadline" term:max : lab_step
scoped syntax "seal_well" term:max : lab_step
scoped syntax "incubate_well" term:max "at" fuzzy_qty "for" fuzzy_qty "evapRate" term:max : lab_step
scoped syntax "mix_well" term:max "shear" fuzzy_qty "strokes" fuzzy_qty : lab_step
scoped syntax "observe_until" term:max "phenom" str "sensor" str "window" fuzzy_qty "cutoff" term:max : lab_step

scoped syntax "fstep%" lab_step : term

macro_rules
  | `(fstep% xfer $s -> $d vol $v:fuzzy_qty pipTol $tol) =>
      `(FuzzyStep.transfer $s $d (fqty% $v) $tol)
  | `(fstep% xfer_quench $s -> $d vol $v:fuzzy_qty lag $l:fuzzy_qty deadline $dl) =>
      `(FuzzyStep.transfer $s $d (fqty% $v) 0 (fqty% $l) (some $dl))
  | `(fstep% seal_well $w) =>
      `(FuzzyStep.seal $w)
  | `(fstep% incubate_well $w at $t:fuzzy_qty for $d:fuzzy_qty evapRate $ev) =>
      `(FuzzyStep.incubate $w (fqty% $t) (fqty% $d) $ev)
  | `(fstep% mix_well $w shear $sh:fuzzy_qty strokes $st:fuzzy_qty) =>
      `(FuzzyStep.agitate $w (fqty% $sh) (fqty% $st))
  | `(fstep% observe_until $w phenom $ph sensor $sid window $win:fuzzy_qty cutoff $hc) =>
      `(FuzzyStep.observeUntil $w $ph $sid (fqty% $win) $hc none)

scoped macro "lab_protocol " nm:str " with_wells " "[" ws:term,* "]" " do_steps " "[" ss:lab_step,* "]" : term =>
  `({ name := $nm, wells := [ $[$ws],* ], steps := [ $[fstep% $ss],* ] : FuzzyProgram })

end AutoLabLean.ProtocolDSL
