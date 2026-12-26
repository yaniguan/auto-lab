import AutoLabLean.FuzzyIR
/-!
# AutoLabLean.LexiconGenerated

Auto-generated from `catalog/fuzzy_lexicon_v1.json` -- DO NOT EDIT MANUALLY.
Schema: `fuzzy-lexicon/v1`
SHA-256: `81e140bbb1de4043f8e7e0c3e400feccd7c82d399922f5ae2144cf25cf83ce95`
-/

namespace AutoLabLean.LexiconGenerated

open AutoLabLean.FuzzyIR

def lexiconVersion : String := "fuzzy-lexicon/v1"
def lexiconSha256 : String := "81e140bbb1de4043f8e7e0c3e400feccd7c82d399922f5ae2144cf25cf83ce95"

def roomTemp : FuzzyVal :=
  { suppLo := 180, coreLo := 210, coreHi := 240, suppHi := 270, label := "~roomTemp" }

def coldRoom : FuzzyVal :=
  { suppLo := 20, coreLo := 35, coreHi := 50, suppHi := 80, label := "~coldRoom" }

def onIce : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 20, suppHi := 40, label := "~onIce" }

def body37C : FuzzyVal :=
  { suppLo := 365, coreLo := 368, coreHi := 372, suppHi := 375, label := "~body37C" }

def overnight : FuzzyVal :=
  { suppLo := 28800, coreLo := 43200, coreHi := 50400, suppHi := 64800, label := "~overnight" }

def brieflyWash : FuzzyVal :=
  { suppLo := 10, coreLo := 20, coreHi := 45, suppHi := 90, label := "~brieflyWash" }

def brieflyDry : FuzzyVal :=
  { suppLo := 180, coreLo := 600, coreHi := 900, suppHi := 1200, label := "~brieflyDry" }

def immediately : FuzzyVal :=
  { suppLo := 0, coreLo := 0, coreHi := 5, suppHi := 15, label := "~immediately" }

def dropwise : FuzzyVal :=
  { suppLo := 15, coreLo := 30, coreHi := 90, suppHi := 120, label := "~dropwise" }

def gently : FuzzyVal :=
  { suppLo := 40, coreLo := 80, coreHi := 160, suppHi := 240, label := "~gently" }

def mixWell : FuzzyVal :=
  { suppLo := 180, coreLo := 300, coreHi := 500, suppHi := 750, label := "~mixWell" }

def vigorously : FuzzyVal :=
  { suppLo := 800, coreLo := 1200, coreHi := 1800, suppHi := 2500, label := "~vigorously" }

def quickly : FuzzyVal :=
  { suppLo := 0, coreLo := 5, coreHi := 15, suppHi := 30, label := "~quickly" }

def brieflySpin : FuzzyVal :=
  { suppLo := 2, coreLo := 5, coreHi := 10, suppHi := 15, label := "~brieflySpin" }

def brieflyVortex : FuzzyVal :=
  { suppLo := 2, coreLo := 5, coreHi := 10, suppHi := 20, label := "~brieflyVortex" }

def momentRest : FuzzyVal :=
  { suppLo := 5, coreLo := 15, coreHi := 60, suppHi := 180, label := "~momentRest" }

def dryIce : FuzzyVal :=
  { suppLo := (-800 : Int), coreLo := (-790 : Int), coreHi := (-780 : Int), suppHi := (-760 : Int), label := "~dryIce" }

def freezer20 : FuzzyVal :=
  { suppLo := (-250 : Int), coreLo := (-220 : Int), coreHi := (-180 : Int), suppHi := (-150 : Int), label := "~freezer20" }

def ultraLow80 : FuzzyVal :=
  { suppLo := (-860 : Int), coreLo := (-820 : Int), coreHi := (-780 : Int), suppHi := (-700 : Int), label := "~ultraLow80" }

def warm : FuzzyVal :=
  { suppLo := 300, coreLo := 350, coreHi := 420, suppHi := 500, label := "~warm" }

def standardStrokes : FuzzyVal :=
  { suppLo := 3, coreLo := 5, coreHi := 5, suppHi := 8, label := "~standardStrokes" }

def thoroughStrokes : FuzzyVal :=
  { suppLo := 5, coreLo := 8, coreHi := 10, suppHi := 12, label := "~thoroughStrokes" }

def quickSpinRcf : FuzzyVal :=
  { suppLo := 500, coreLo := 1000, coreHi := 2000, suppHi := 4000, label := "~quickSpinRcf" }

theorem all_generated_lexicon_entries_well_formed :
    roomTemp.wfB = true ∧
    coldRoom.wfB = true ∧
    onIce.wfB = true ∧
    body37C.wfB = true ∧
    overnight.wfB = true ∧
    brieflyWash.wfB = true ∧
    brieflyDry.wfB = true ∧
    immediately.wfB = true ∧
    dropwise.wfB = true ∧
    gently.wfB = true ∧
    mixWell.wfB = true ∧
    vigorously.wfB = true ∧
    quickly.wfB = true ∧
    brieflySpin.wfB = true ∧
    brieflyVortex.wfB = true ∧
    momentRest.wfB = true ∧
    dryIce.wfB = true ∧
    freezer20.wfB = true ∧
    ultraLow80.wfB = true ∧
    warm.wfB = true ∧
    standardStrokes.wfB = true ∧
    thoroughStrokes.wfB = true ∧
    quickSpinRcf.wfB = true := by
  decide

end AutoLabLean.LexiconGenerated
