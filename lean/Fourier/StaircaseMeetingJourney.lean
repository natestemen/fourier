import Fourier.StaircaseMeetingAction

/-!
# Transport of the compact cached cut

All movement on a fixed frontier uses one directed hand-off per edge.
The adjoint moves in reverse order and recovers every temporary bit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch Port RectangleSchedule RectangleSchedule.Geometry

variable {r q b N p t m : ℕ} {f : Frontier} {cs : List Cell} {g : Geometry}

def moveCost (N p t b : ℕ) := 44000*(allocation N p t b).K*(allocation N p t b).D^3

namespace Shelf
variable (R : Shelf (allocation N p t b) b r q)
    (fit : HandOff.count (allocation N p t b) ≤ m) (av : Ready r q f cs)

def right (i : ℕ) : ℕ → Circuit (m+R.width)
  | 0 => []
  | k+1 => right i k ++ R.move fit av (i+k)

theorem right_cost (i k : ℕ) :
    (R.right fit av i k).length ≤ k*moveCost N p t b := by
  induction k with
  | zero => simp [right]
  | succ k ih =>
    rw [right,List.length_append,Nat.succ_mul]
    exact Nat.add_le_add ih (R.move_length _ _ _)

def travel (i j : ℕ) : Circuit (m+R.width) :=
  if i ≤ j then R.right fit av i (j-i) else reverse (R.right fit av j (i-j))

theorem travel_cost (i j : ℕ) :
    (R.travel fit av i j).length ≤ (i-j+(j-i))*moveCost N p t b := by
  rw [travel]
  split
  · rw [Nat.sub_eq_zero_of_le (show i ≤ j by omega),zero_add]
    exact R.right_cost _ _ _ _
  · rw [reverse_length,Nat.sub_eq_zero_of_le (show j ≤ i by omega),add_zero]
    exact R.right_cost _ _ _ _

variable (T : Lists.Format N p t b) (small : b ≤ 2*N) (normal : Lists.Canonical T)
    (good : R.Fits g)

include small normal good in
theorem right_at (i k : ℕ) (bound : i+k ≤ r+q) (x : g.Cut f cs) :
    eval (R.right fit av i k) (ket (R.atVertex fit T i x)) =
      ket (R.atVertex fit T (i+k) x) := by
  induction k with
  | zero => simp [right]
  | succ k ih =>
    rw [right,eval_append,ih (by omega),R.step fit T small normal good av (i+k) (by omega)]
    rfl

include small normal good in
theorem travel_at (i j : ℕ) (l : i ≤ r+q) (u : j ≤ r+q) (x : g.Cut f cs) :
    eval (R.travel fit av i j) (ket (R.atVertex fit T i x)) =
      ket (R.atVertex fit T j x) := by
  rw [travel]
  split
  · rw [R.right_at fit av T small normal good _ _ (by omega),Nat.add_sub_of_le (by omega)]
  · rw [eval_reverse]
    apply (eval (R.right fit av j (i-j))).injective
    rw [LinearIsometryEquiv.apply_symm_apply,R.right_at fit av T small normal good _ _ (by omega),
      Nat.add_sub_of_le (by omega)]

include small normal good in
theorem transport (i j : ℕ) (l : i ≤ r+q) (u : j ≤ r+q) (x : g.Cut f cs → ℂ) :
    eval (R.travel fit av i j) (R.vector fit T i x) = R.vector fit T j x := by
  simp only [vector,map_sum,map_smul,R.travel_at fit av T small normal good i j l u]

end Shelf
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
