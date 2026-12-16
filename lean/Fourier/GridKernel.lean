import Fourier.GridTransport

/-!
# A signed subspace suffices at every scheduled rectangle

Execute the two lists of slab changes at the entrance, a single
rectangle kernel, then both inverse lists at the exit. The kernel is
tested only on inputs with both sets of characters. The reference
implementation below uses the entire uncompressed singleton rectangle.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Contents.Reading.Bank Young Strip Layout Carrier.Circuit Arbitrary

variable {n b : ℕ} {a f : Frontier} {cs : List Cell} {s : Orientation}

abbrev Task (b : ℕ) := Pair (Address b) (Address b)

def before (n : ℕ) (p : Task b) := cut n p.2.lo p.2.hi p.1.lo
def after (n : ℕ) (p : Task b) := cut n p.2.lo p.2.hi p.1.hi

structure Legal (n : ℕ) (p : Task b) : Prop where
  xl : p.1.lo ≤ p.1.hi
  xr : p.1.hi ≤ n
  yl : p.2.lo ≤ p.2.hi
  yr : p.2.hi ≤ n

theorem Legal.route {p : Task b} (h : Legal n p) :
    Route n (before n p) (batch p) (after n p) := cut_route h.xl h.xr h.yl

structure Window (n b : ℕ) where
  file : Record n b
  task : Task b
  used : task ∈ itinerary file
  legal : Legal n task
  rest : List Cell
  reach : Reachable n (before n task) (batch task ++ rest)

namespace Window
variable (q : Window n b) (s : Orientation)

def finish := q.reach.traverse q.legal.route

abbrev Source := Space s (before n q.task) (batch q.task ++ q.rest)
abbrev Target := Space s (after n q.task) q.rest

def ordinary : q.Source s ≃ₗ[ℂ] q.Target s :=
  transfer s q.reach q.legal.route (List.Perm.refl _)

def launch : q.Source s →ₗ[ℂ] q.Source s :=
  (meeting q.task).enter (actions b s q.reach) q.file

def restore : q.Target s →ₗ[ℂ] q.Target s :=
  (meeting q.task).leave (actions b s q.finish) q.file

def Signed (v : q.Source s) := (meeting q.task).SignedInput (actions b s q.reach) q.file v

theorem signed (sch : Schedule b) (v : GroupN n → ℂ) :
    q.Signed s (q.launch s (branch s q.reach v q.file)) :=
  (meeting q.task).ready q.file (valid s _) (commute b s _) sch (fit n)
    (prepared s q.reach v q.file)

theorem natural (i : Key b) :
    Across (actions b s q.reach i) (actions b s q.finish i) (q.ordinary s).toLinearMap :=
  move s q.reach q.legal.route (List.Perm.refl _) i

theorem transport (v : GroupN n → ℂ) :
    q.ordinary s (branch s q.reach v q.file) = branch s q.finish v q.file :=
  branch_transfer s q.reach v q.file q.legal.route (List.Perm.refl _)

end Window

abbrev Kernel (n b : ℕ) (s : Orientation) :=
  (q : Window n b) → q.Source s →ₗ[ℂ] q.Target s

def Correct (K : Kernel n b s) :=
  ∀ q u, q.Signed s u → K q u = q.ordinary s u

def reference (n b : ℕ) (s : Orientation) : Kernel n b s := fun q => (q.ordinary s).toLinearMap

theorem reference_correct (n b : ℕ) (s : Orientation) : Correct (reference n b s) :=
  fun _ _ _ => rfl

def cross (K : Kernel n b s) (q : Window n b) : q.Source s →ₗ[ℂ] q.Target s :=
  (q.restore s).comp ((K q).comp (q.launch s))

theorem cross_branch (sch : Schedule b) {K : Kernel n b s} (ok : Correct K)
    (q : Window n b) (v : GroupN n → ℂ) :
    cross K q (branch s q.reach v q.file) = branch s q.finish v q.file := by
  rw [cross,LinearMap.comp_apply,LinearMap.comp_apply,ok q _ (q.signed s sch v)]
  exact ((meeting q.task).cancel q.file (valid s _) (q.natural s) _).trans (q.transport s v)

/-- Actual recursion over the rectangular itinerary. Its labels can be
empty intervals and need no exceptional case. -/
inductive Trace (n : ℕ) : Frontier → List (Task b) → Frontier → Type
  | nil (a : Frontier) : Trace n a [] a
  | step {p : Task b} {ps : List (Task b)} {f : Frontier}
      (h : Legal n p) (tail : Trace n (after n p) ps f) :
      Trace n (before n p) (p::ps) f

theorem trace_exists {ps : List (Task b)} (h : Sweep n a ps f) : Nonempty (Trace n a ps f) := by
  induction h with
  | nil => exact ⟨.nil _⟩
  | @step x y xs d xl xr yl yr _ ih =>
    exact ⟨Trace.step (p := (x,y)) (ps := xs) (f := d) ⟨xl,xr,yl,yr⟩ ih.some⟩

def plan (sch : Schedule b) (small : n ≤ b) (m : Record n b) :=
  (trace_exists (complete sch small m)).some

end Fourier.RectangleSchedule.UnitGrid.Chunks
