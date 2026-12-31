import Fourier.StaircasePortConvert

/-!
# The full cost of both directions of the mask decoder

The reverse lookup is included. Relative to the walk's public plan,
both the gate count and the peak workspace here are cubic in D.
-/

noncomputable section
namespace Fourier.Staircase.Port
open CliffordT Boolean Antisym

variable (a : FiniteExterior.Plan)

def scratch := max (Sorter.write a).size (Reader.erase a).size
def total := span a + scratch a + 2^a.height

def circuit : Circuit (total a) :=
  Convert.circuit (Sorter.write a) (Reader.erase a) (le_max_left _ _) (le_max_right _ _)

theorem sizes :
    (Sorter.write a).size ≤ 800*a.K*a.D^3 ∧ (Reader.erase a).size ≤ 74000*a.K*a.D^3 ∧
    span a ≤ 500*a.K*a.D^3 ∧ 2^a.height ≤ 2*a.K*a.D^3 := by
  have hn : 2^a.height ≤ 2*a.K := a.overhead
  have he : a.height ≤ a.round.f := levels a.round le_rfl
  have hp := a.size_pos
  have hk := a.positive
  have hh : a.height+1 ≤ 3*a.D := by have := a.round.width_bound; have := a.depth_round; omega
  have hw : Antisym.bits a+2 ≤ 82*a.D := by unfold Antisym.bits seedBits; have := a.depth_round; omega
  have base : 1 ≤ a.K*a.D^3 := Nat.mul_pos hk (Nat.pow_pos hp)
  have lift : a.D ≤ a.D^3 := le_self_pow₀ hp (by decide)
  refine ⟨?_,?_,?_,?_⟩
  · apply (Sorter.price a.height).trans
    have ht := Nat.mul_le_mul (Nat.mul_le_mul_left 14 hn) (Nat.pow_le_pow_left hh 3)
    linarith only [ht,base]
  · apply (Reader.price a).trans
    have ht := Nat.mul_le_mul (Nat.mul_le_mul (Nat.mul_le_mul_left 50 hn)
      (Nat.pow_le_pow_left hh 2)) hw
    linarith only [ht,base]
  · unfold span Arithmetic.Transfer.width Arithmetic.Transfer.bank
    have ht := Nat.mul_le_mul (show 2^a.height+1 ≤ 3*a.K by omega)
      (show Antisym.bits a ≤ 82*a.D by omega)
    linarith only [ht,base,Nat.mul_le_mul_left a.K lift]
  · exact hn.trans (Nat.le_mul_of_pos_right _ (Nat.pow_pos hp))

theorem space : total a ≤ 10^5*a.K*a.D^3 := by
  obtain ⟨f,g,e,t⟩ := sizes a
  unfold total scratch
  rw [max_def]
  split <;> linarith only [f,g,e,t,Nat.zero_le (a.K*a.D^3)]

theorem gates : (circuit a).length ≤ 10^7*a.K*a.D^3 := by
  obtain ⟨f,g,e,t⟩ := sizes a
  apply (Convert.gates _ _ _ _).trans
  linarith only [f,g,e,t,Nat.zero_le (a.K*a.D^3)]

theorem run {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Exterior.Basis α k) :
    eval (circuit a) (Exterior.Batch.ket
      (layout (scratch a) (fun _ : Fin (span a) => false) (occupied a ca P))) =
      Exterior.Batch.ket (layout (scratch a) (pair a ca hk P) (fun _ : Fin (2^a.height) => false)) :=
  Convert.clean _ _ _ _ _ _ (Sorter.written a ca hk P) (Reader.erased a ca hk P)

end Fourier.Staircase.Port
