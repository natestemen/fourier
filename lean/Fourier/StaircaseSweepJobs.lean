import Fourier.StaircaseSweepPackets
import Fourier.StaircaseSweepManifest

/-!
# The ordered event stream for the signed Fourier sweeps

Each letter position is a potential ordinary endpoint slot. Matching an
exterior label can mask the slot but cannot create additional positions.
The line number and side are shared by all positions of one packet.
-/

namespace Fourier.Staircase.Sweep
open RectangleSchedule

inductive Event
  | start
  | letter (pack side : Bool) (line pos : ℕ)
  | mixed (cell : Cell)
  | stop
  deriving DecidableEq

inductive Job
  | start
  | letters (pack side : Bool) (line : ℕ) (positions : List ℕ)
  | mixed (cell : Cell)
  | stop
  | idle
  deriving DecidableEq

def Job.actions : Job → List Event
  | .start => [.start]
  | .letters p s i xs => xs.map (.letter p s i)
  | .mixed c => [.mixed c]
  | .stop => [.stop]
  | .idle => []

def Job.Fits (w : ℕ) : Job → Prop
  | .letters _ _ _ xs => xs.length ≤ w
  | _ => True

namespace Manifest

def positions (pack : Bool) (n : ℕ) :=
  if pack then (List.range n).reverse else List.range n

theorem length_positions (p : Bool) (n : ℕ) : (positions p n).length = n := by
  cases p <;> simp [positions]

variable (p s : Bool) (w : ℕ)

/-- Packing applies the adjoints in reverse chain order. -/
def order {α : Type} (x y : List α) := if p then y ++ x else x ++ y

theorem order_length {α : Type} (x y : List α) :
    (order p x y).length = x.length + y.length := by
  cases p <;> simp [order,Nat.add_comm]

theorem order_mem {α : Type} (x y : List α) (a : α) :
    a ∈ order p x y ↔ a ∈ x ∨ a ∈ y := by
  cases p <;> simp [order,or_comm]

theorem order_actions (x y : List Job) :
    (order p x y).flatMap Job.actions = order p (x.flatMap Job.actions) (y.flatMap Job.actions) := by
  cases p <;> simp [order]

def endpoint : ℕ → List ℕ → List Event
  | _,[] => []
  | i,n::ns => order p ((positions p n).map (.letter p s i)) (endpoint (i+1) ns)

def loads : ℕ → List ℕ → List Job
  | _,[] => []
  | i,n::ns => order p ((packets w (positions p n)).map (.letters p s i)) (loads (i+1) ns)

theorem load_action (hw : 0 < w) (i : ℕ) (ns : List ℕ) :
    (loads p s w i ns).flatMap Job.actions = endpoint p s i ns := by
  induction ns generalizing i with
  | nil => rfl
  | cons n ns ih =>
    rw [loads,endpoint,order_actions,ih,List.flatMap_map]
    congr 1
    change List.flatMap (List.map (Event.letter p s i)) _ = _
    rw [List.flatMap_def,← List.map_flatten,packets_all hw]

theorem load_length (i : ℕ) (ns : List ℕ) :
    w*(loads p s w i ns).length ≤ ns.sum + w*ns.length := by
  induction ns generalizing i with
  | nil => simp [loads]
  | cons n ns ih =>
    rw [loads,order_length,List.length_map,List.sum_cons,List.length_cons,
      Nat.mul_add,Nat.mul_succ]
    have h := packets_count w (positions p n)
    rw [length_positions] at h
    specialize ih (i+1)
    omega

theorem load_width {i : ℕ} {ns : List ℕ} {j : Job}
    (h : j ∈ loads p s w i ns) : j.Fits w := by
  induction ns generalizing i with
  | nil => simp [loads] at h
  | cons n ns ih =>
    rw [loads,order_mem] at h
    rcases h with h|h
    · obtain ⟨xs,hx,rfl⟩ := List.mem_map.mp h
      exact packets_width hx
    · exact ih h

variable (z : Manifest)

def actions :=
  [Event.start] ++ endpoint true false 0 z.rows ++ endpoint true true 0 z.cols ++
  (cells z.rows.length z.cols.length).map Event.mixed ++
  endpoint false true 0 z.cols ++ endpoint false false 0 z.rows ++ [Event.stop]

def jobs :=
  [Job.start] ++ loads true false w 0 z.rows ++ loads true true w 0 z.cols ++
  (cells z.rows.length z.cols.length).map Job.mixed ++
  loads false true w 0 z.cols ++ loads false false w 0 z.rows ++ [Job.stop]

theorem ordered (hw : 0 < w) : (z.jobs w).flatMap Job.actions = z.actions := by
  simp only [jobs,actions,List.flatMap_append,load_action _ _ _ hw]
  have f (cs : List Cell) :
      (cs.map Job.mixed).flatMap Job.actions = cs.map Event.mixed := by
    induction cs <;> simp_all [Job.actions]
  rw [f]
  rfl

theorem fits {j : Job} (h : j ∈ z.jobs w) : j.Fits w := by
  simp only [jobs,List.mem_append,List.mem_singleton,List.mem_map] at h
  rcases h with ((((((rfl|h)|h)|⟨c,_,rfl⟩)|h)|h)|rfl) <;> first
    | exact True.intro
    | exact load_width _ _ _ h

theorem job_count (h : 0 < z.info.rows ∧ 0 < z.info.cols) :
    w * (z.jobs w).length ≤ 2*z.info.letters + 7*w*z.info.cells := by
  change 0 < z.rows.length ∧ 0 < z.cols.length at h
  have a := Nat.mul_pos h.1 h.2
  have r := Nat.le_mul_of_pos_right z.rows.length h.2
  have c := Nat.le_mul_of_pos_left z.cols.length h.1
  simp only [jobs,List.length_append,List.length_singleton,List.length_map,
    cell_count,Meeting.letters,info,Meeting.cells,Nat.mul_add]
  linarith only [load_length true false w 0 z.rows,load_length true true w 0 z.cols,
    load_length false true w 0 z.cols,load_length false false w 0 z.rows,
    Nat.mul_le_mul_left w a,Nat.mul_le_mul_left w r,Nat.mul_le_mul_left w c]

end Manifest
end Fourier.Staircase.Sweep
