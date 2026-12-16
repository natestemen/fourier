import Fourier.HomogeneousHorner

/-!
# Division-free numerators for the three fixed-denominator series

The denominator's factorial cancels the small public divisor. The
remaining division by a signed power is an exact multiplication by
a complementary power with a single, common orientation. Homogeneous
Horner evaluation therefore suffices even for the variable-center
series. Only the last fixed-point rounding needs a divider.
-/

namespace Fourier.Fmm.Integer.Expression
open Finset CliffordT.Boolean.Arithmetic.RingTape

theorem cancel {n i k : ℕ} (hi : 0 < i) (h : i ∣ n.factorial) (hk : k ≤ n)
    {c σ : ℤ} (hc : c ≠ 0) (hs : |c| = σ*c) :
    (denom n c:ℤ) / ((i:ℤ)*c^k) = ((n.factorial / i:ℕ):ℤ)*c^(n-k)*σ^n := by
  have e : (n.factorial:ℤ) = (i:ℤ)*((n.factorial / i:ℕ):ℤ) := by
    exact_mod_cast (Nat.mul_div_cancel' h).symm
  apply Int.ediv_eq_of_eq_mul_right (mul_ne_zero (by positivity) (pow_ne_zero _ hc))
  rw [denom,Nat.cast_mul,Nat.cast_pow,Int.natCast_natAbs,hs,mul_pow,e]
  conv_lhs => rw [show c^n = c^k*c^(n-k) by rw [←pow_add,Nat.add_sub_of_le hk]]
  ring

variable {α : Type}

def Realizes (q : Ratio α) (s : α → ℤ) (t : Fraction) :=
  q.num.eval s = t.num ∧ q.den.eval s = (t.den:ℤ)

def common (n : ℕ) (c : Term α) (σ : ℤ) :=
  Term.mul (.lit n.factorial) (Term.power (.mul (.lit σ) c) n)

theorem common_eval (n : ℕ) (c : Term α) (s : α → ℤ) (σ : ℤ)
    (hs : |c.eval s| = σ*c.eval s) : (common n c σ).eval s = (denom n (c.eval s):ℤ) := by
  rw [common,Term.eval_mul,Term.power_eval,Term.eval_mul,denom,Nat.cast_mul,Nat.cast_pow,
    Int.natCast_natAbs,hs]
  rfl

def oddTerm (p : ℕ) (u c : Term α) : Ratio α :=
  ⟨Term.mul (Term.mul u c) (Term.homogeneous p (Term.mul u u) (Term.mul c c)
    (fun i => .lit (2*(((2*p).factorial / (2*i+1):ℕ):ℤ)))),common (2*p) c 1⟩

theorem odd_realizes (p : ℕ) (u c : Term α) (s : α → ℤ) (hc : 0 < c.eval s) :
    Realizes (oddTerm p u c) s (odd p (u.eval s) (c.eval s) hc.ne') := by
  have hs : |c.eval s| = 1 * c.eval s := by rw [abs_of_pos hc,one_mul]
  refine ⟨?_,common_eval _ _ _ _ hs⟩
  unfold oddTerm odd fixed
  dsimp only
  rw [Term.eval_mul,Term.eval_mul,Term.homogeneous_eval,mul_sum]
  refine sum_congr rfl ?_
  intro i hi
  have h := mem_range.mp hi
  rw [cancel (by omega) (Nat.dvd_factorial (by omega) (by omega)) (by omega) hc.ne' hs,
    one_pow,Term.eval_mul,Term.eval_mul,Term.eval,←sq,←sq,←pow_mul,←pow_mul,
    show 2*p-(2*i+1) = 2*(p-1-i)+1 by omega,pow_succ,pow_succ]
  ring

def powerTerm (p : ℕ) (c : Term α) (σ : ℤ) (M : ℕ → Term α) : Ratio α :=
  ⟨Term.mul (.lit (σ^p)) (Term.homogeneous p (.lit 1) c (fun i =>
    .mul (M (i+1)) (.lit ((p.factorial/(i+1):ℕ):ℤ)))),common p c σ⟩

theorem power_realizes (p : ℕ) (c : Term α) (σ : ℤ) (M : ℕ → Term α)
    (s : α → ℤ) (hc : c.eval s ≠ 0) (hs : |c.eval s| = σ*c.eval s) :
    Realizes (powerTerm p c σ M) s (powers p (c.eval s) hc (fun i => (M i).eval s)) := by
  refine ⟨?_,common_eval _ _ _ _ hs⟩
  unfold powerTerm powers fixed
  dsimp only
  rw [Term.eval_mul,Term.homogeneous_eval,mul_sum]
  refine sum_congr rfl ?_
  intro i hi
  have h := mem_range.mp hi
  rw [cancel (by omega) (Nat.dvd_factorial (by omega) h) h hc hs,Term.eval_mul,
    Term.eval,Term.eval,Term.eval,one_pow,show p-(i+1) = p-1-i by omega]
  ring

def expTerm (p : ℕ) (x : Term α) : Ratio α :=
  let D := denom (16*p) (2^p)
  ⟨Term.homogeneous (16*p) x (.lit 1) (fun i =>
      .lit ((D:ℤ) / ((i.factorial:ℤ)*(2^p)^i))),.lit D⟩

theorem exp_realizes (p : ℕ) (x : Term α) (s : α → ℤ) :
    Realizes (expTerm p x) s (exponential p (x.eval s)) := by
  refine ⟨?_,rfl⟩
  unfold expTerm exponential fixed
  dsimp only
  rw [Term.homogeneous_eval]
  refine sum_congr rfl ?_
  intro i _
  rw [Term.eval,Term.eval,one_pow,mul_one,mul_comm]

end Fourier.Fmm.Integer.Expression
