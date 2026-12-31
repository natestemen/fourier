import Fourier.StaircaseCauchyCompactWord

/-!
# Resources with coherent preparation and erasure

The alignment tape costs O(K D³) qubits. The final copy includes
every zero bit of the mass workspace. The two applications of the
record oracle are charged outside all amplification rounds.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Synthesis

variable (a : Plan)

theorem breadth_bound : breadth a ≤ 10^7*(guarded a).D^2 := by
  have h := Deck.word_bound a
  have d := (guarded a).depth
  have t := (guarded a).word_bound
  have e : (guarded a).D ≤ (guarded a).D^2 := le_self_pow₀ (guarded a).size_pos (by decide)
  rw [breadth,Raw.size,span_eq]
  omega

theorem slots_bound : Deck.slots a*breadth a ≤ 10^11*a.K*a.D^2 := by
  have h := Nat.mul_le_mul (LaunchCost.slots (guarded a)) (breadth_bound a)
  have g := Particle.Tagged.guarded_cost a 2
  unfold Deck.slots Deck.height
  linarith only [h,g,Nat.zero_le (a.K*a.D^2)]

theorem scratch_bound : (task a).size ≤ 10^13*a.K*a.D^3 := by
  change (assemble a).size ≤ _
  have f : 9+6*a.f ≤ 15*a.D := by have := a.width_bound; have := a.size_pos; omega
  have g := Nat.mul_le_mul f (slots_bound a)
  have p : 1 ≤ a.K*a.D^3 := Nat.mul_le_mul a.positive (Nat.one_le_pow _ _ a.size_pos)
  linarith only [assemble_cost a,g,p]

theorem reserve : 10^7*a.K*a.D^3 ≤ work a := by
  have h : a.f ≤ a.round.f := by
    apply Layout.ceilLog_le_iff.mpr
    exact (Nat.add_le_add_right a.covered 1).trans (Layout.ceilLog_cover _)
  have d : a.D ≤ (guarded a).D := by
    change 2+a.d+a.f+a.r ≤ 2+a.d+a.round.f+(a.r+2+2+2)
    omega
  have t : a.D^3 ≤ (guarded a).D^4 :=
    (Nat.pow_le_pow_left d 3).trans (Nat.pow_le_pow_right (guarded a).size_pos (by decide))
  have k : 10^7*a.K ≤ 10^9*(guarded a).K := Nat.mul_le_mul (by decide) a.covered
  apply (Nat.mul_le_mul k t).trans
  change scratch (guarded a) ≤
    Deck.width a + scratch (guarded a) + Deck.size a + (task a).size
  exact ((Nat.le_add_left _ _).trans (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _)

theorem space : qubits a ≤ 10^29*a.K*a.D^5 := by
  rw [qubits,work]
  linarith only [Deck.qubit_bound a,scratch_bound a,bits_bound a,
    grow a 1 5 (by decide),grow a 3 5 (by decide),Nat.zero_le (a.K*a.D^5)]

theorem gates (K : Routine) : (word a K).length ≤ 10^37*(K.factor+1)*a.K*a.D^7 := by
  apply (Place.length (Deck.working a) (task a) (Deck.word a K)).trans
  have e : 2*(30*(task a).size+Deck.size a) ≤ 10^30*a.K*a.D^7 := by
    linarith only [scratch_bound a,Deck.size_bound a,
      grow a 3 7 (by decide),grow a 6 7 (by decide),Nat.zero_le (a.K*a.D^7)]
  apply (Nat.add_le_add (Deck.resource a K).2 e).trans
  linarith only [Nat.zero_le (a.K*a.D^7),Nat.zero_le (K.factor*a.K*a.D^7)]

theorem resource (K : Routine) : qubits a ≤ 10^29*a.K*a.D^5 ∧
    (word a K).length ≤ 10^37*(K.factor+1)*a.K*a.D^7 :=
  ⟨space a,gates a K⟩

end Compact
end Fourier.Staircase.Cauchy
