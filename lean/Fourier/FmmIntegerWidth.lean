import Fourier.FmmIntegerMass

/-!
# Integer envelopes for the fixed-denominator evaluators

An envelope of w allows a signed magnitude up to 2^w inclusive, so two
extra physical bits suffice for sign and the endpoint. Partial sums
below may be over arbitrary subsets, in particular prefixes of any
evaluation order or of a segmented scan.
-/

namespace Fourier.Fmm.Integer
open FiniteExterior Finset Layout

def Fits (w : ℕ) (x : ℤ) := x.natAbs ≤ 2^w
def Safe (w : ℕ) (q : Fraction) := Fits w q.num ∧ q.den ≤ 2^w

namespace Fits
variable {w v : ℕ} {x y : ℤ}

theorem mono (h : Fits w x) (e : w ≤ v) : Fits v x :=
  le_trans h (Nat.pow_le_pow_right (by decide) e)

theorem mul (h : Fits w x) (g : Fits v y) : Fits (w+v) (x*y) := by
  rw [Fits,Int.natAbs_mul,pow_add]
  exact Nat.mul_le_mul h g

theorem add (h : Fits w x) (g : Fits w y) : Fits (w+1) (x+y) := by
  apply (Int.natAbs_add_le _ _).trans
  rw [pow_succ,Nat.mul_two]
  exact Nat.add_le_add h g

theorem pow (h : Fits w x) (k : ℕ) : Fits (w*k) (x^k) := by
  rw [Fits,Int.natAbs_pow,pow_mul]
  exact Nat.pow_le_pow_left h _

theorem div (h : Fits w x) (y : ℤ) : Fits w (x/y) := (Int.natAbs_ediv_le_natAbs _ _).trans h

theorem nat {n : ℕ} (h : n ≤ 2^w) : Fits w (n:ℤ) := by simpa [Fits] using h

theorem sum {Z : Type*} (I : Finset Z) (f : Z → ℤ) (hc : I.card ≤ 2^v)
    (h : ∀ i ∈ I, Fits w (f i)) : Fits (v+w) (∑ i ∈ I, f i) := by
  apply (Int.natAbs_sum_le _ _).trans
  apply (sum_le_sum (g := fun _ => 2^w) h).trans
  rw [sum_const,smul_eq_mul,pow_add]
  exact Nat.mul_le_mul_right _ hc

end Fits

namespace Safe
variable {w v : ℕ} {q r : Fraction}

theorem mono (h : Safe w q) (e : w ≤ v) : Safe v q :=
  ⟨h.1.mono e,h.2.trans (Nat.pow_le_pow_right (by decide) e)⟩

theorem plus (h : Safe w q) (g : Safe v r) : Safe (w+v+1) (q.plus r) := by
  have a := h.1.mul (Fits.nat g.2)
  have b := g.1.mul (Fits.nat h.2)
  rw [Nat.add_comm v w] at b
  refine ⟨a.add b,?_⟩
  change q.den*r.den ≤ _
  rw [pow_succ,pow_add]
  exact (Nat.mul_le_mul h.2 g.2).trans (Nat.le_mul_of_pos_right _ (by decide))

theorem times (h : Safe w q) {z : ℤ} (g : Fits v z) : Safe (v+w) (q.times z) :=
  ⟨g.mul h.1, h.2.trans (Nat.pow_le_pow_right (by decide) (Nat.le_add_left _ _))⟩

theorem units (h : Safe w q) (p : ℕ) : Fits (w+p) (q.units p) :=
  (h.1.mul (show Fits p (2^p) by simp [Fits,Int.natAbs_pow])).div _

end Safe

theorem partial_sum {n D w : ℕ} {u v : ℕ → ℤ} (hn : n ≤ 2^w) (hd : D ≤ 2^w)
    (hu : ∀ i < n, Fits w (u i)) (I : Finset ℕ) (hi : I ⊆ range n) :
    Fits (3*w) (∑ i ∈ I, u i * ((D:ℤ)/v i)) := by
  rw [show 3*w = w+(w+w) by omega]
  exact Fits.sum _ _ ((card_le_card hi).trans (by rwa [card_range]))
    fun i h => (hu i (mem_range.mp (hi h))).mul ((Fits.nat hd).div _)

theorem safe_fixed {n D w : ℕ} {u v : ℕ → ℤ} (h : 0 < D)
    (hn : n ≤ 2^w) (hd : D ≤ 2^w) (hu : ∀ i < n, Fits w (u i)) :
    Safe (3*w) (fixed n D h u v) :=
  ⟨partial_sum hn hd hu _ (subset_refl _),hd.trans (Nat.pow_le_pow_right (by decide) (by omega))⟩

def base (a : Plan) := a.p + width (16*a.p) + a.d + a.f + 4

theorem W_eq (a : Plan) : a.W = (16*a.p+1)*base a := rfl
theorem base_le (a : Plan) : base a ≤ a.W := by
  rw [W_eq]
  exact Nat.le_mul_of_pos_left _ (by omega)

theorem size_le (a : Plan) : 16*a.p ≤ 2^base a :=
  (Nat.le_succ _).trans ((ceilLog_cover _).trans
    (Nat.pow_le_pow_right (by decide) (show width (16*a.p) ≤ base a by unfold base; omega)))

theorem denom_le (a : Plan) {n : ℕ} {c : ℤ} (hn : n ≤ 2*a.p) (hc : Fits (base a) c) :
    denom n c ≤ 2^a.W := by
  have h : n ≤ 2^base a := le_trans (by omega) (size_le a)
  apply (Nat.mul_le_mul ((Nat.factorial_le_pow n).trans (Nat.pow_le_pow_left h n))
    (Nat.pow_le_pow_left hc n)).trans
  rw [←pow_mul,←pow_add,W_eq]
  apply Nat.pow_le_pow_right (by decide)
  nlinarith [Nat.mul_le_mul_left (base a) hn]

theorem safe_odd (a : Plan) {u c : ℤ} (hu : Fits (base a) u) (hc : Fits (base a) c)
    (h : c ≠ 0) : Safe (3*a.W) (odd a.p u c h) := by
  apply safe_fixed _ ((show a.p ≤ 16*a.p by omega).trans
    ((size_le a).trans (Nat.pow_le_pow_right (by decide) (base_le a)))) (denom_le a le_rfl hc)
  intro i hi
  apply ((show Fits 1 2 by unfold Fits; decide).mul (hu.pow (2*i+1))).mono
  rw [W_eq]
  have hb : 1 ≤ base a := by unfold base; omega
  nlinarith [Nat.mul_le_mul_left (base a) hi]

theorem safe_powers (a : Plan) {c : ℤ} (hc : Fits (base a) c) (h : c ≠ 0)
    (M : ℕ → ℤ) (hm : ∀ i ≤ a.p, Fits a.W (M i)) : Safe (3*a.W) (powers a.p c h M) := by
  apply safe_fixed _ ((show a.p ≤ 16*a.p by omega).trans
    ((size_le a).trans (Nat.pow_le_pow_right (by decide) (base_le a)))) (denom_le a (by omega) hc)
  exact fun i hi => hm _ hi

theorem safe_exponential (a : Plan) {x : ℤ} (hx : Fits (base a) x) :
    Safe (3*a.W) (exponential a.p x) := by
  apply safe_fixed _ ((size_le a).trans (Nat.pow_le_pow_right (by decide) (base_le a)))
    (exponential_denominator a x)
  intro i hi
  apply (hx.pow i).mono
  rw [W_eq,mul_comm (base a)]
  exact Nat.mul_le_mul_right _ (by omega)

end Fourier.Fmm.Integer
