import Fourier.StaircaseExchangeTicket

/-!
# Public precision for synchronized exchange words

The padded slot count is bounded by b⁴ throughout the large-width
range. It includes the two secondary streams and every cell of all
four virtual rectangles. No estimate on a realized recursion is used.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream Primary

variable {η : Type} {q b m x d : ℕ} {p : Program η q b m}

theorem aligned_cap {es : List Event} {s k : ℕ} {rs : List (Option Request)}
    (ok : Schedule s k es) (pos : 0 < s) (eq : (align s s es).map Event.mark = rs) :
    rs.length ≤ s*expansion := by
  rw [← eq,List.length_map,(aligned_schedule ok).length]
  exact aligned_size ok pos

theorem fee_bound (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m) (a : p.Cells x d) :
    fee b m x ≤ b^4 := by
  obtain ⟨N,P,A,eq⟩ := a.shape
  have hp : 0 < M := by decide
  have hb := hp.trans_le big
  have main := aligned_cap (outer_schedule A hx big wide) (by unfold count;positivity)
    (outer_layout hx big wide A)
  have active := aligned_cap (inner_schedule A hx big) (by unfold activeCount;positivity)
    (inner_layout hx big A)
  have mult : expansion ≤ 29*b := by unfold expansion;omega
  have reg : regular b ≤ 520*b*b := by
    rw [regular_eq]
    exact Nat.mul_le_mul_right b (Nat.mul_le_mul_left 520 big)
  have cells : regular b*expansion ≤ 15080*b^3 :=
    (Nat.mul_le_mul reg mult).trans_eq (by ring)
  have bb : b ≤ b^3 := le_self_pow₀ hb (by decide)
  have base : 15126 ≤ b := (by decide : 15126 ≤ M).trans big
  have total : 15126*b^3 ≤ b^4 := (Nat.mul_le_mul_right (b^3) base).trans_eq (by ring)
  unfold fee innerTicks
  unfold regular at cells
  linarith only [main,active,cells,bits_fit big wide,bb,base,total]

theorem Program.tape_bound (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (a : p.Cells x d) {N : ℕ} (cap : b ≤ N) :
    ticks (p.tape x) ≤ (N+1)^4 := by
  rw [p.tape_ticks hx big wide dense a]
  exact (fee_bound hx big wide a).trans (Nat.pow_le_pow_left (by omega) 4)

theorem Program.tape_precision (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (dense : m^3 < b^8) (a : p.Cells x d) {N : ℕ} (cap : b ≤ N) (r : ℕ) :
    (ticks (p.tape x) : ℝ)*tol (localBits N r ((N+1)^4)) ≤ tol (callBits N r) :=
  (mul_le_mul_of_nonneg_right
    (Nat.cast_le.mpr (Program.tape_bound hx big wide dense a cap)) (tol_nonneg _)).trans
    (local_sum _ _ _)

end Fourier.Staircase.Exchange.Budget
