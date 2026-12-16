import Fourier.FmmMomentOracle

/-!
# The physical circuit's gate and workspace exponents

Use a common padded length 2^(f+1) in both runs. The charge ladder's
short operand is essential to the all-history bound: a multiplication
by a fresh W-bit factor for every power would cost an extra factor D
in tape. These estimates include the output array itself.
-/

namespace Fourier.Fmm.Shared
open FiniteExterior Layout CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

def height (a : Plan) := a.f+1

theorem capacity (a : Plan) : 2*a.K ≤ 2^height a ∧ 2^height a ≤ 4*a.K := by
  have lo : a.K+1 ≤ 2^a.f := ceilLog_cover _
  have hi : 2^a.f ≤ 2*a.K := by
    cases he : a.f with
    | zero => have := a.positive; simp; omega
    | succ n =>
      have h : 2^n < a.K+1 := lt_of_not_ge fun hu => by
        have e : a.f ≤ n := ceilLog_le_iff.mpr hu
        omega
      rw [pow_succ]
      omega
  rw [height,pow_succ]
  omega

private theorem grow (a : Plan) (j : ℕ) (h : j ≤ 5) : a.K*a.D^j ≤ a.K*a.D^5 :=
  Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos h)

private theorem span_bound (a : Plan) : span a ≤ 1000002*a.D^2 := by
  rw [span_eq]
  have h := a.word_bound
  have t : 1 ≤ a.D^2 := Nat.one_le_pow _ _ a.size_pos
  omega

namespace Input
variable (a : Plan)

theorem copy_bound : count a (height a) ≤ 10^9*a.K*a.D^5 := by
  have hc := (capacity a).2
  have hd := a.depth
  have hd' : a.d ≤ a.D := by omega
  have hp := a.p_bound
  have hw := span_bound a
  unfold count widthOut
  calc
    _ ≤ a.D*4*((48*a.D)*(4*a.K))*(1000002*a.D^2) := by gcongr
    _ ≤ _ := by linarith only [grow a 4 (by decide),Nat.zero_le (a.K*a.D^5)]

theorem history_bound : a.d*4*budget a (height a) ≤ 10^11*a.K*a.D^5 := by
  have hc := (capacity a).2
  have hd := a.depth
  have hd' : a.d ≤ a.D := by omega
  have hp := a.p_bound
  have hp' : a.p ≤ 48*a.D := by omega
  have hw := span_bound a
  have hh : height a + 1 ≤ 3*a.D := by unfold height; have := a.width_bound; omega
  have hk : a.d+3 ≤ 3*a.D := by omega
  have ht : a.d+4 ≤ 4*a.D := by omega
  have ht' : a.d+4+1 ≤ 5*a.D := by omega
  have hu : headerWidth a ≤ 5*a.D := ht'
  unfold budget sweepCost Frame.mergeBill
  calc
    _ ≤ a.D*4*(4*a.K*(10*(3*a.D)+1+
        48*a.D*(a.D*(1000002*a.D^2+5*(1000002*a.D^2+a.D))+5*(1000002*a.D^2)))+
        48*a.D*(0+2*(4*a.K)*(5*(4*a.D)+8*(1000002*a.D^2))+
        4*a.K*(3*a.D)*(5*(5*a.D)+6*(5*a.D+1000002*a.D^2)+6*(1000002*a.D^2)))) := by
          gcongr
    _ ≤ _ := by
      linarith only [grow a 1 (by decide),grow a 2 (by decide),grow a 3 (by decide),
        grow a 4 (by decide),Nat.zero_le (a.K*a.D^5)]

variable {a} {n k : ℕ} (I : Input a n k)

theorem compiled_space :
    I.scratch (height a) + count a (height a) ≤ k + 10^12*a.K*a.D^5 := by
  have hh := I.space (height a)
  have ch := copy_bound a
  have t := history_bound a
  linarith

theorem compiled_gates :
    (I.circuit (height a)).length ≤ 30*k + 10^13*a.K*a.D^5 := by
  have hh := I.gates (height a)
  have ch := copy_bound a
  have t := history_bound a
  linarith

end Input
end Fourier.Fmm.Shared
