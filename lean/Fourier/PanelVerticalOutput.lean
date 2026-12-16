import Fourier.PanelVerticalMatrix

/-!
# Full vertical output vector

The vertical destination coefficients reconstruct the complete
exchanged vector. This conjugation uses the inverse gauge defined
with the same physical box order as the forward pass.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Young.TransposeBranch Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (T : Fill h.right)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (sg : ∀ j < q, h.sign (col j) = g.sign (col j))

include pos' in
theorem backward_destination (y : x.Fixed h) :
    Gauge.backward h.right.card x.virtualSeries.top (x.destination E T y) =
      y.val.chainSign • x.verticalDestination T y :=
  Gauge.chain_backward T
    (show y.val.imageSeries.D 0 = h.right from y.val.end_shape _ le_rfl)
    ((y.property _ le_rfl).symm.trans y.val.same_endpoint.symm) y.val.imageSeries.valid pos'

include right pos in
theorem vertical_action :
    acts (shape x.virtualSeries.top) (x.imageSeries.physical Z).perm (x.verticalSource T) =
      (x.exchangeSign Z * x.chainSign) •
        Gauge.backward h.right.card x.virtualSeries.top (x.exchanged (Z := Z) T) := by
  rw [← Gauge.backward_forward (d := h.right.card)
    (acts (shape x.virtualSeries.top) (x.imageSeries.physical Z).perm (x.verticalSource T)),
    Gauge.intertwine (Gauge.twist_plan _ _ (x.exchange_late (Z := Z) right)),
    x.forward_source T right pos,Gauge.acts_scale,Gauge.plan_sign,smul_smul]
  funext U
  simp only [Gauge.backward,Pi.smul_apply,smul_eq_mul,exchanged,exchangeSign]
  ring

include E left right pos pos' sg in
theorem vertical_expansion :
    Wave.synth (x.verticalDestination T) (x.verticalCoefficient T Z) =
      acts (shape x.virtualSeries.top) (x.imageSeries.physical Z).perm (x.verticalSource T) := by
  rw [x.vertical_action T right pos,← x.full_expansion E T left right pos pos' sg]
  funext U
  change (∑ y, x.verticalCoefficient T Z y * x.verticalDestination T y U) =
    _ * (Gauge.phase h.right.card U * ∑ y, x.coefficient E T y *
      x.destination E T y ((tableaux _).symm U))
  simp only [Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  have eq := congrFun (x.backward_destination E T pos' y) U
  rw [Gauge.backward,Pi.smul_apply,smul_eq_mul] at eq
  rw [x.vertical_matrix E T right pos pos' y,mul_left_comm (Gauge.phase _ _) _ _,eq]
  ring

end Fourier.RectangleSchedule.Geometry.Seam
