import Fourier.StaircaseExchangeCompressed
import Fourier.PrimaryCorners

/-!
# Corner bound for the actual secondary carrier

Every active cut is a subshape of the rounded endpoint. Its width
from the left endpoint of the reduced plan is at most b. This gives
a corner bound uniform over all orderings, including the intermediate
Young shapes encountered in an index change. The old cutoff on b is
not needed for the plateau inequality.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Contents Secondary Young Young.Cut.Panel PanelScale Primary YoungDiagram
open RectangleSchedule RectangleSchedule.Geometry
open DiagramWindow DiagramWindow.Ribbon

variable {b m n k : ℕ}

theorem sparse_round (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    {D A : YoungDiagram} (area : D.card ≤ m) (eq : A = rounded D (steps b m) 0)
    {a : ℕ} (span : A.card-a ≤ b) : Sparse m b a A := by
  have hb : 0 < b := (by decide : 0 < M).trans_le big
  let q := steps b m
  have mult (i : ℕ) : q * (D.rowLen i / q) = A.rowLen i := by
    rw [eq,rounded_initial,Nat.mul_comm]
  intro K sub late
  refine corners hb (hb.trans_le wide) dense.le (occupied K) (fun i => D.rowLen i / q)
    K.rowLen q (Nat.le_ceil _) ?_ (fun i => (occupied_iff K i).mp) ?_ ?_
  · simp_rw [mult]
    have under : A ≤ D := eq.symm ▸ rounded_le D (steps b m) 0
    exact (rows_le A _).trans ((size_le under).trans area)
  · intro i _
    rw [mult]; exact contained.mp sub i
  · simp_rw [mult]
    exact (loss_le sub).trans ((Nat.sub_le_sub_left late _).trans span)

variable {xs ys : List ℕ} {D : YoungDiagram} (V : Series (n+k) (steps b m))
    (start : V.cut 0 = n) (P : Plan (n+k)) (last : P.c = n+k)
    (base : D.card = P.a) (left : xs.sum = P.x) (right : ys.sum = P.y)
    (y : (joint V D (xs ++ ys)).OpenInput (xs ++ ys).length (steps b m))

include start last base left right in
theorem active_sparse (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (cap : P.x+P.y ≤ b) {B : Shape (n+k)} (area : n+k ≤ m)
    (tip : V.D 0 = rounded B.val (steps b m) 0) :
    Sparse m b (reducedPlan V D xs ys y).a (V.D 0) := by
  apply sparse_round big wide dense (B.property.le.trans area) tip
  obtain ⟨l,r,endAt⟩ := reducedPlan_caps V start P last base left right y
  have := (reducedPlan V D xs ys y).ab
  have := (reducedPlan V D xs ys y).bc
  unfold Plan.x Plan.y at *
  omega

include start last base left right in
theorem active_ribbon (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (cap : P.x+P.y ≤ b) {B : Shape (n+k)} (area : n+k ≤ m)
    (tip : V.D 0 = rounded B.val (steps b m) 0)
    {v j : ℕ} (A : Shapes (reducedPlan V D xs ys y) v j) (t : Job) (step : Move)
    {K T : YoungDiagram} (thin : Thin K T) (sub : T ≤ V.D 0)
    (loc : K.card = t.base A + width (t.operands A 0).weight step.pre) :
    (Fintype.card (Component K T) : ℝ) ≤ 3 * Z b m ∧
      ((DiagramWindow.Ribbon.Sweep.shared K T).card : ℝ) ≤ 24 * Z b m + 4 := by
  have h := active_sparse V start P last base left right y big wide dense cap area tip
  apply h.ribbon thin sub
  rw [loc,Job.base]
  exact (Nat.le_add_right _ _).trans (Nat.le_add_right _ _)

end Fourier.Staircase.Exchange
