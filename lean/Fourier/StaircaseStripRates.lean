import Fourier.StaircaseStripStep

/-!
# Total cost of a signed emission

This includes constructing the unsorted inputs, all probability
rotations and their synthesis, and the reversible register update.
The b spectator bits are passed through without a charge per bit.
-/

namespace Fourier.Staircase.Peel.Step
open CliffordT CliffordT.Synthesis FiniteExterior

variable (a : Plan) (b r : ℕ) (K : Routine) (ok : r ≤ a.K)

def cost := 10^26*(K.factor+1)*a.K*(plan a).D^6
def workspace := 10^23*a.K*(plan a).D^5

private theorem depth : a.d+1 ≤ (plan a).D :=
  (Nat.le_succ _).trans (plan a).depth

private theorem long (n : ℕ) (e : n ≠ 0) : a.d+1 ≤ (plan a).D^n :=
  (depth a).trans (Nat.le_self_pow e _)

include ok in
private theorem lines (n : ℕ) (e : n ≠ 0) : r*(a.d+1) ≤ a.K*(plan a).D^n :=
  Nat.mul_le_mul ok (long a _ e)

theorem gates : (circuit a b r K ok).length ≤ cost a K := by
  have h : (adjust a b r ok).length ≤
      4*(r*(30*Delta.size (a.d+1)+(a.d+1)))+r*(a.d+1) :=
    Shift.count (Device.extent a) b r _ _
  have t := Signed.price a b r K
  have e := Pack.count a b r
  have q := Nat.mul_le_mul_left a.K
    (Nat.pow_le_pow_right (plan a).size_pos (show 2 ≤ 6 by decide))
  have g : 1 ≤ a.K*(plan a).D^6 :=
    (Nat.one_le_pow _ _ (plan a).size_pos).trans (Nat.le_mul_of_pos_left _ a.positive)
  rw [circuit,sample,List.length_append,List.length_append,List.length_append,reverse_length,cost]
  unfold Delta.size Delta.stage Test.endAt at h
  unfold Sign.Ports.size at t
  have f := lines a r ok 6 (by decide)
  linarith only [h,t,e,q,g,f,Nat.zero_le (r*a.d),Nat.zero_le (K.factor*a.K*(plan a).D^6)]

include ok in
theorem space : Signed.wires a b r ≤ b+workspace a := by
  apply (Device.space a (Signed.front a b r)).trans
  have f := lines a r ok 5 (by decide)
  have g : 1 ≤ a.K*(plan a).D^5 :=
    (Nat.one_le_pow _ _ (plan a).size_pos).trans (Nat.le_mul_of_pos_left _ a.positive)
  unfold Signed.front Record.size Record.fixed Record.side workspace
  linarith only [f,g]

end Fourier.Staircase.Peel.Step
