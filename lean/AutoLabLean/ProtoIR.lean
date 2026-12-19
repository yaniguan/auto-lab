/-
ProtoIR v0: a typed protocol IR for REHEARSAL_CAP programs, lowered to Lean 4 with every field kept.

Units follow the twin: volumes and solute amounts in the program's integer units, temperatures in C,
durations in s. Each step carries the character span of the source line it came from. The expected
final state (`expect`) is written by the environment from its own simulation of the reference, never by
the generator, and `check` compares the plan's simulated end state against it.
-/
namespace AutoLabLean.ProtoIR

structure Span where
  lo : Nat
  hi : Nat
deriving Repr, DecidableEq, BEq

structure Well where
  id : Nat
  vol : Nat
  cap : Nat
  dead : Nat
  sol : Nat
  buf : Bool
  samp : Bool
  frozen : Bool
  sealed : Bool
deriving Repr, DecidableEq, BEq

inductive HoleKind where
  | tacit
  | endpoint
  | judgment
deriving Repr, DecidableEq, BEq

inductive Op where
  | pick
  | drop
  | xfer (kind : Nat) (src dst vol : Nat)   -- kind 0 = xfer, 1 = xfera, 2 = xferb
  | mix (well vol reps : Nat)
  | inc (well : Nat) (tempC : Nat) (secs : Nat)
  | ret (well vol : Nat)
  | waste (well vol : Nat)
  | seal (well : Nat)
  | thaw (well : Nat)
deriving Repr, DecidableEq, BEq

structure Step where
  op : Op
  resource : String
  src : Span
deriving Repr, DecidableEq, BEq

structure Hole where
  kind : HoleKind
  obligation : String
  timeoutS : Nat           -- 0 means no timeout: the hole needs human confirmation
  src : Span
deriving Repr, DecidableEq, BEq

structure Expect where
  well : Nat
  vol : Nat
  sol : Nat
  samp : Bool
deriving Repr, DecidableEq, BEq

/-- One instruction of the source, parsed by the environment (never by the generator). -/
structure SourceItem where
  src : Span
  op : Op
deriving Repr, DecidableEq, BEq

structure Protocol where
  name : String
  pipMin : Nat
  pipMax : Nat
  sourceLen : Nat
  wells : List Well
  steps : List Step
  holes : List Hole
  expect : List Expect
  source : List SourceItem
deriving Repr

/-- The resource is a function of the op, never taken from a model's output. -/
def canonicalResource : Op → String
  | .pick | .drop | .xfer .. | .mix .. | .ret .. | .waste .. => "pipette"
  | .inc .. => "incubator"
  | .seal .. => "sealer"
  | .thaw .. => "thaw_station"

abbrev State := List Well

def find (s : State) (w : Nat) : Option Well := s.find? (·.id == w)

def upd (s : State) (w : Well) : State := s.map fun x => if x.id == w.id then w else x

def take (w : Well) (v : Nat) : Well × Nat :=
  let moved := if w.vol == 0 then 0 else w.sol * v / w.vol
  ({ w with vol := w.vol - v, sol := w.sol - moved }, moved)

/-- One step of the liquid model; `none` when the step is physically invalid. -/
def stepState (pipMin pipMax : Nat) (s : State) : Op → Option State
  | .xfer k a b v => do
    let src ← find s a
    let dst ← find s b
    if a == b || v > pipMax || v < (if k == 2 then 1 else pipMin) then none
    else if src.frozen || dst.frozen || src.sealed || dst.sealed then none
    else if src.dead + v > src.vol || dst.vol + v > dst.cap then none
    else
      let (src', moved) := take src v
      let s1 := upd s src'
      let dst' := { dst with vol := dst.vol + v, sol := dst.sol + moved,
                             buf := dst.buf || src.buf, samp := dst.samp || src.samp }
      some (upd s1 dst')
  | .waste a v => do
    let w ← find s a
    if v == 0 || v > pipMax || w.dead + v > w.vol || w.frozen || w.sealed then none
    else some (upd s (take w v).1)
  | .mix a v r => do
    let w ← find s a
    if r == 0 || v < pipMin || v > pipMax || w.dead + v > w.vol || w.frozen || w.sealed then none else some s
  | .ret a v => do
    let w ← find s a
    if v < pipMin || v > pipMax || w.dead + v > w.vol || w.frozen || w.sealed then none else some s
  | .inc a t d => do
    let w ← find s a
    if d == 0 || t < 4 || t > 98 || w.frozen || (t ≥ 80 && !w.sealed) then none else some s
  | .seal a => do
    let w ← find s a
    if w.sealed then none else some (upd s { w with sealed := true })
  | .thaw a => do
    let w ← find s a
    if !w.frozen then none else some (upd s { w with frozen := false })
  | .pick | .drop => some s

def run (p : Protocol) : Option State :=
  p.steps.foldlM (fun s st => stepState p.pipMin p.pipMax s st.op) p.wells

def spansOrdered : List Step → Bool
  | a :: b :: r => a.src.hi ≤ b.src.lo && spansOrdered (b :: r)
  | _ => true

def nonVacuous (p : Protocol) : Bool := !p.steps.isEmpty && !p.expect.isEmpty
def resourcesCanonical (p : Protocol) : Bool := p.steps.all fun st => st.resource == canonicalResource st.op
def spansInSource (p : Protocol) : Bool :=
  p.steps.all (fun st => st.src.lo < st.src.hi && st.src.hi ≤ p.sourceLen) &&
  p.holes.all (fun h => h.src.lo < h.src.hi && h.src.hi ≤ p.sourceLen)
def endpointsGuarded (p : Protocol) : Bool :=
  p.holes.all fun h => h.kind != .endpoint || h.obligation != ""
/-- Fidelity to the source: the plan is exactly the source instructions, in source order. Together with
`spansOrdered` this rules out reordering, relabeling a step's span, dropping or inventing a step. -/
def faithful (p : Protocol) : Bool :=
  decide (p.steps.map (fun st => (st.src, st.op)) = p.source.map (fun it => (it.src, it.op)))

def expectationsHold (p : Protocol) : Bool :=
  match run p with
  | none => false
  | some s => p.expect.all fun e =>
      match find s e.well with
      | none => false
      | some w => w.vol == e.vol && w.sol == e.sol && w.samp == e.samp

/-- Plan check: non-empty, canonical resources, source spans in order, guarded endpoints, faithful to
the source instructions, and the simulated end state equals the environment's expectation. -/
def check (p : Protocol) : Bool :=
  nonVacuous p && resourcesCanonical p && spansInSource p && spansOrdered p.steps &&
  endpointsGuarded p && faithful p && expectationsHold p

theorem check_nonempty {p : Protocol} (h : check p = true) : p.steps ≠ [] := by
  intro hnil
  simp [check, nonVacuous, hnil] at h

theorem check_resources {p : Protocol} (h : check p = true) :
    ∀ st ∈ p.steps, st.resource = canonicalResource st.op := by
  simp only [check, nonVacuous, resourcesCanonical, Bool.and_eq_true, List.all_eq_true, beq_iff_eq] at h
  exact h.1.1.1.1.1.2

theorem check_expect {p : Protocol} (h : check p = true) : expectationsHold p = true := by
  simp only [check, Bool.and_eq_true] at h
  exact h.2

theorem check_faithful {p : Protocol} (h : check p = true) :
    p.steps.map (fun st => (st.src, st.op)) = p.source.map (fun it => (it.src, it.op)) := by
  simp only [check, faithful, Bool.and_eq_true, decide_eq_true_eq] at h
  exact h.1.2

/-- Canonical text rendering, read back by the Python side to close the round trip. -/
def renderOp : Op → String
  | .pick => "pick"
  | .drop => "drop"
  | .xfer k a b v => s!"xfer {k} {a} {b} {v}"
  | .mix a v r => s!"mix {a} {v} {r}"
  | .inc a t d => s!"inc {a} {t} {d}"
  | .ret a v => s!"ret {a} {v}"
  | .waste a v => s!"waste {a} {v}"
  | .seal a => s!"seal {a}"
  | .thaw a => s!"thaw {a}"

def renderKind : HoleKind → String
  | .tacit => "tacit"
  | .endpoint => "endpoint"
  | .judgment => "judgment"

def b2s (b : Bool) : String := if b then "1" else "0"

def render (p : Protocol) : String :=
  let hdr := s!"P|{p.name}|{p.pipMin}|{p.pipMax}|{p.sourceLen}"
  let ws := p.wells.map fun w =>
    s!"W|{w.id}|{w.vol}|{w.cap}|{w.dead}|{w.sol}|{b2s w.buf}|{b2s w.samp}|{b2s w.frozen}|{b2s w.sealed}"
  let ss := p.steps.map fun st => s!"S|{renderOp st.op}|{st.resource}|{st.src.lo}|{st.src.hi}"
  let hs := p.holes.map fun h => s!"H|{renderKind h.kind}|{h.obligation}|{h.timeoutS}|{h.src.lo}|{h.src.hi}"
  let es := p.expect.map fun e => s!"E|{e.well}|{e.vol}|{e.sol}|{b2s e.samp}"
  let os := p.source.map fun it => s!"O|{renderOp it.op}|{it.src.lo}|{it.src.hi}"
  String.intercalate "\n" ([hdr] ++ ws ++ ss ++ hs ++ es ++ os)

end AutoLabLean.ProtoIR
