import Fourier.StaircaseExchangeMeeting
import Fourier.StaircaseExchangeSigned

/-!
# Columns of the two-bank ordinary cell

A forward crossing places its signed midpoint on the first bank.
An inverse crossing places the midpoint on the second. The other
bank is the prepared one-node vacuum.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Contents Exterior Exterior.Batch FiniteExterior Staircase.Cauchy DiagramWindow.Ribbon

namespace Duplex
variable {n t : ℕ}

theorem basis (x : Bits n) (y : Bits t) :
    pair (ket x) (ket y) = ket (Fin.append x y) := by
  ext b
  obtain ⟨⟨s,u⟩,rfl⟩ := (Fin.appendEquiv n t).surjective b
  change pair _ _ (Fin.append s u) = ket (Fin.append x y) (Fin.append s u)
  rw [pair_at]
  have e : (Fin.append s u = Fin.append x y) ↔ (s = x ∧ u = y) :=
    ⟨RectangleSchedule.UnitGrid.Chunks.Binary.pieces,fun h => congrArg₂ Fin.append h.1 h.2⟩
  simp only [ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,e]
  split_ifs <;> simp_all

def linear (x : State n) (inverse : Bool) : State n →ₗ[ℂ] State (n+n) where
  toFun y := if inverse then pair x y else pair y x
  map_add' y z := by cases inverse <;> ext <;> simp [pair,add_mul,mul_add]
  map_smul' c y := by cases inverse <;> ext <;> simp [pair,mul_assoc,mul_left_comm]

def bind (inverse : Bool) (x y : Bits n) :=
  if inverse then Fin.append x y else Fin.append y x

theorem linear_basis (inverse : Bool) (x y : Bits n) :
    linear (ket x) inverse (ket y) = ket (bind inverse x y) := by
  cases inverse <;> exact basis _ _

end Duplex

namespace Ribbon
variable {m k h v N : ℕ} {K : Shape m} {B : Shape (m+k+h)} {a : Plan} (H : Ribbon a K B v N)

abbrev vacuum (a : Plan) := Idle.label (enough a)

def before (i : Source .horizontal K B) := beforeCount K.val B.val (inLabels H.thin H.deg i)
def after (i : Target .horizontal K B) := afterCount K.val B.val h (outLabels H.thin H.deg i)

theorem enter_sum (x : Space (Source .horizontal K B)) :
    H.enter x = ∑ i, x i • ((-1:ℂ)^beforeCount K.val B.val (inLabels H.thin H.deg i) • ket (payload H.geometry H.degree (inLabels H.thin H.deg i))) := by
  calc
    _ = ∑ i, x i • H.enter (EuclideanSpace.basisFun _ ℂ i) := by
      conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
      simp only [enter,Far.code,Far.raise,Far.load,Antisym.sector,map_sum,map_smul,
        EuclideanSpace.basisFun_repr]
    _ = _ := by
      simp only [H.source_one]

theorem leave_sum (y : Space (Target .horizontal K B)) :
    H.leave y = ∑ i, y i • ((-1:ℂ)^afterCount K.val B.val h (outLabels H.thin H.deg i) • ket (payload H.geometry H.degree (outLabels H.thin H.deg i))) := by
  calc
    _ = ∑ i, y i • H.leave (EuclideanSpace.basisFun _ ℂ i) := by
      conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr y]
      simp only [leave,Far.code,Far.raise,Far.load,Antisym.sector,map_sum,map_smul,
        EuclideanSpace.basisFun_repr]
    _ = _ := by
      simp only [H.target_one]

theorem packed_in (L : Synthesis.Routine) (d : Bool) (x : Space (Source .horizontal K B)) :
    (signal L a).port d (H.enter x) =
      ∑ i, x i • ((-1:ℂ)^beforeCount K.val B.val (inLabels H.thin H.deg i) • ket (Duplex.bind d (vacuum a) (payload H.geometry H.degree (inLabels H.thin H.deg i)))) := by
  change Duplex.linear (Idle.standby (enough a)) d (H.enter x) = _
  rw [Idle.basis,H.enter_sum,map_sum]
  simp only [map_smul,Duplex.linear_basis,vacuum]

theorem packed_out (L : Synthesis.Routine) (d : Bool) (y : Space (Target .horizontal K B)) :
    (signal L a).port d (H.leave y) =
      ∑ i, y i • ((-1:ℂ)^afterCount K.val B.val h (outLabels H.thin H.deg i) • ket (Duplex.bind d (vacuum a) (payload H.geometry H.degree (outLabels H.thin H.deg i)))) := by
  change Duplex.linear (Idle.standby (enough a)) d (H.leave y) = _
  rw [Idle.basis,H.leave_sum,map_sum]
  simp only [map_smul,Duplex.linear_basis,vacuum]

end Ribbon
end Fourier.Staircase.Exchange.Hardware
