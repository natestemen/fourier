import Fourier.FmmEvaluator

/-!
# Exact common-denominator integer series

This implementation uses a signed numerator and a positive natural
denominator. Each partial sum has a *fixed* denominator. Every division
inside a sum is exact, including odd powers of negative box centers.
There is one signed floor division after the whole rational expression.
-/

namespace Fourier.Fmm.Integer
open FiniteExterior Finset

structure Fraction where
  num : ℤ
  den : ℕ
  pos : 0 < den

namespace Fraction

def value (q : Fraction) : ℚ := (q.num:ℚ)/q.den

def plus (q r : Fraction) : Fraction :=
  ⟨q.num*r.den + r.num*q.den,q.den*r.den,Nat.mul_pos q.pos r.pos⟩

def times (q : Fraction) (m : ℤ) : Fraction :=
  ⟨m*q.num,q.den,q.pos⟩

def units (q : Fraction) (p : ℕ) : ℤ := (q.num * 2^p) / q.den

theorem plus_value (q r : Fraction) : (q.plus r).value = q.value + r.value := by
  have u := q.pos
  have v := r.pos
  simp only [value,plus,Int.cast_add,Int.cast_mul,Int.cast_natCast,Nat.cast_mul]
  field_simp

theorem times_value (q : Fraction) (m : ℤ) : (q.times m).value = (m:ℚ)*q.value := by
  rw [value,times,value]
  simp [mul_div_assoc]

theorem units_eq (q : Fraction) (p : ℕ) : q.units p = ⌊q.value*2^p⌋ := by
  rw [units,← Rat.floor_intCast_div_natCast,value,div_mul_eq_mul_div]
  push_cast
  rfl

end Fraction

/-- Each term is u(i)/v(i). The factor D/v(i) is an exact signed
integer, certified by the divisibility condition below. -/
def fixed (n D : ℕ) (h : 0 < D) (u v : ℕ → ℤ) : Fraction :=
  ⟨∑ i ∈ range n, u i * ((D:ℤ) / v i),D,h⟩

theorem fixed_value (n D : ℕ) (h : 0 < D) (u v : ℕ → ℤ)
    (hv : ∀ i < n, v i ∣ (D:ℤ)) :
    (fixed n D h u v).value = ∑ i ∈ range n, (u i:ℚ) / v i := by
  rw [Fraction.value,fixed]
  dsimp only
  rw [Int.cast_sum,sum_div]
  apply sum_congr rfl
  intro i hi
  have he := Int.ediv_mul_cancel (hv i (mem_range.mp hi))
  have he' : ((((D:ℤ) / v i):ℤ):ℚ) * (v i:ℚ) = D := by exact_mod_cast he
  have hD : (D:ℚ) ≠ 0 := by positivity
  have h0 : (v i:ℚ) ≠ 0 := fun e => hD (by rw [← he',e,mul_zero])
  rw [Int.cast_mul,div_eq_div_iff hD h0,mul_assoc,he']

def denom (n : ℕ) (c : ℤ) : ℕ := n.factorial * c.natAbs^n

theorem denom_pos (n : ℕ) {c : ℤ} (h : c ≠ 0) : 0 < denom n c :=
  Nat.mul_pos (Nat.factorial_pos _) (pow_pos (Int.natAbs_pos.mpr h) _)

theorem divides {n k s : ℕ} (c : ℤ) (hs : s ∣ n.factorial) (hk : k ≤ n) :
    (s:ℤ) * c^k ∣ (denom n c:ℤ) := by
  rw [denom,Nat.cast_mul,Nat.cast_pow,Int.natCast_natAbs,←abs_pow]
  exact mul_dvd_mul (Int.natCast_dvd_natCast.mpr hs) ((dvd_abs _ _).mpr (pow_dvd_pow _ hk))

def odd (p : ℕ) (u c : ℤ) (hc : c ≠ 0) :=
  fixed p (denom (2*p) c) (denom_pos _ hc)
    (fun i => 2*u^(2*i+1)) (fun i => ((2*i+1:ℕ):ℤ)*c^(2*i+1))

theorem odd_value (p : ℕ) (u c : ℤ) (hc : c ≠ 0) :
    (odd p u c hc).value = Evaluator.odd p ((u:ℚ)/c) := by
  have dv (i : ℕ) (hi : i < p) : ((2*i+1:ℕ):ℤ)*c^(2*i+1) ∣ (denom (2*p) c:ℤ) :=
    divides c (Nat.dvd_factorial (by omega) (by omega)) (by omega)
  rw [odd,fixed_value _ _ _ _ _ dv,Evaluator.odd,mul_sum]
  apply sum_congr rfl
  intro i _
  push_cast
  rw [div_pow,mul_div_assoc,div_mul_eq_div_div,div_right_comm]

def powers (p : ℕ) (c : ℤ) (hc : c ≠ 0) (M : ℕ → ℤ) :=
  fixed p (denom p c) (denom_pos _ hc) (fun i => M (i+1))
    (fun i => ((i+1:ℕ):ℤ)*c^(i+1))

theorem powers_value (p : ℕ) (c : ℤ) (hc : c ≠ 0) (M : ℕ → ℤ) :
    (powers p c hc M).value =
       ∑ i ∈ range p, (M (i+1):ℚ) / ((i+1:ℚ) * (c:ℚ)^(i+1)) := by
  have dv (i : ℕ) (hi : i < p) : ((i+1:ℕ):ℤ)*c^(i+1) ∣ (denom p c:ℤ) :=
    divides c (Nat.dvd_factorial (by omega) hi) hi
  rw [powers,fixed_value _ _ _ _ _ dv]
  push_cast
  rfl

def exponential (p : ℕ) (x : ℤ) :=
  fixed (16*p) (denom (16*p) (2^p)) (denom_pos _ (by positivity))
    (fun i => x^i) (fun i => (i.factorial:ℤ)*(2^p)^i)

theorem exponential_value (p : ℕ) (x : ℤ) :
    (exponential p x).value = Evaluator.taylor p ((x:ℚ)/2^p) := by
  have dv (i : ℕ) (hi : i < 16*p) :
      (i.factorial:ℤ)*(2^p)^i ∣ (denom (16*p) (2^p):ℤ) :=
    divides _ (Nat.factorial_dvd_factorial hi.le) hi.le
  rw [exponential,fixed_value _ _ _ _ _ dv,Evaluator.taylor]
  apply sum_congr rfl
  intro i _
  push_cast
  rw [div_pow]
  ring

theorem exponential_denominator (a : Plan) (x : ℤ) :
    (exponential a.p x).den ≤ 2^a.W := by
  change denom (16*a.p) (2^a.p) ≤ _
  rw [denom,Int.natAbs_pow,show (2:ℤ).natAbs=2 by rfl,←pow_mul]
  exact a.denominator.le

end Fourier.Fmm.Integer
