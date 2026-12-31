import Fourier.StaircaseCauchyShift

/-!
# Overhead of the distant extra pole

The grid depth grows by O(r + log K) bits. Hence the same
asymptotic qubit and gate rates hold in the original plan.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Far
open CliffordT.Synthesis Layout

theorem cost (a : Plan) : (plan a).K ≤ 2*a.K ∧ (plan a).D ≤ 6*a.D := by
  have bound : FiniteExterior.width (a.K+1) ≤ FiniteExterior.width a.K + 1 := by
    apply ceilLog_le_iff.mpr
    rw [pow_succ]
    have h : a.K + 1 ≤ 2^FiniteExterior.width a.K := ceilLog_cover _
    omega
  have h := a.positive
  simp only [plan,Fmm.Square.starPlan,shift,bits,Plan.D,Plan.f]
  omega

theorem resource (a : Plan) (K : Routine) :
    Deck.qubits (plan a) ≤ 10^33*a.K*a.D^5 ∧
    (Deck.word (plan a) K).length ≤ 10^42*(K.factor+1)*a.K*a.D^7 := by
  obtain ⟨h,t⟩ := cost a
  obtain ⟨q,g⟩ := Deck.resource (plan a) K
  constructor
  · apply q.trans
    calc
      _ ≤ 10^28 * (2*a.K) * (6*a.D)^5 := by gcongr
      _ ≤ _ := by linarith only [Nat.zero_le (a.K*a.D^5)]
  · apply g.trans
    calc
      _ ≤ 10^36 * (K.factor+1) * (2*a.K) * (6*a.D)^7 := by gcongr
      _ ≤ _ := by linarith only [Nat.zero_le (K.factor*a.K*a.D^7),Nat.zero_le (a.K*a.D^7)]

end Far
end Fourier.Staircase.Cauchy
