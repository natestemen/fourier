import Fourier.FmmSquareRange
import Fourier.FmmResidues

/-!
# Square residues from one charged cloud

The same two moment signs and the same fixed-point formats as in
the star case produce all masses. No special column is requested.
-/

noncomputable section
namespace Fourier.Fmm.Square
open FiniteExterior Moments Real Finset ExteriorAngles Layout
variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)

def cloud : Cloud p (I ⊕ I) where
  support := univ
  point := Sum.elim S.x S.y
  charge := Sum.elim (fun _ => -1) (fun _ => 1)
  count := by rw [card_univ,Fintype.card_sum];have := S.cap;omega
  bound j _ := by cases j with
    | inl i => exact S.x_grid i
    | inr j => exact S.y_grid j
  unit j _ := by cases j <;> norm_num

theorem potential (z : ℕ) : S.cloud.potential z =
    (∑ j, log ((z:ℝ)-S.y j)) - ∑ i, log ((z:ℝ)-S.x i) := by
  rw [Cloud.potential,show S.cloud.support = univ by rfl,Fintype.sum_sum_type]
  simp only [Cloud.logTerm,cloud,Sum.elim_inl,Sum.elim_inr,log_abs,neg_one_mul,one_mul,
    sum_neg_distrib,sub_eq_add_neg]
  rw [add_comm]

private theorem log_product (x y : I → ℕ) (inj : Function.Injective x)
    (apart : ∀ i j, x i ≠ y j) (i : I) :
    log ((∏ j, ((x i:ℝ)-y j)) / ∏ k ∈ univ.erase i, ((x i:ℝ)-x k)) =
      (∑ j, log ((x i:ℝ)-y j)) - ∑ k, log ((x i:ℝ)-x k) := by
  have n1 : ∀ j ∈ (univ : Finset I), (x i:ℝ) - y j ≠ 0 := fun j _ =>
    sub_ne_zero.mpr (by exact_mod_cast apart i j)
  have n2 : ∀ k ∈ univ.erase i, (x i:ℝ) - x k ≠ 0 := fun k hk =>
    sub_ne_zero.mpr (by exact_mod_cast inj.ne (ne_of_mem_erase hk).symm)
  rw [log_div (prod_ne_zero_iff.mpr n1) (prod_ne_zero_iff.mpr n2),
    log_prod n1,log_prod n2,sum_erase_eq_sub (mem_univ i)]
  simp

theorem log_row (i : I) : log (S.a i ^ 2) = S.cloud.potential (S.x i) := by
  rw [S.a_sq,S.potential,log_product _ _ S.x_inj S.disjoint]

theorem log_col (j : I) : log (S.b j ^ 2) = -S.cloud.potential (S.y j) := by
  rw [S.b_sq,neg_div,log_neg_eq_log,S.potential,neg_sub,
    log_product _ _ S.y_inj (fun j i => (S.disjoint i j).symm)]

def rowWord (i : I) := ⌊S.cloud.approximate (S.x i) 1 * 2^p.B⌋₊
def colWord (j : I) := ⌊S.cloud.approximate (S.y j) (-1) * 2^p.B⌋₊

theorem rowWord_spec (i : I) : Rel (p.u/16) (S.a i ^ 2) (decode p (S.rowWord i)) := by
  have e : Rel (p.u/16) (S.a i ^ 2) (S.cloud.approximate (S.x i) 1) := by
    refine ⟨sq_nonneg _,S.cloud.relative _ (S.x_grid i) (by norm_num) ?_
      (S.row_range i).1 (S.row_range i).2⟩
    rw [one_mul,S.log_row]
  rw [rowWord,Cloud.approximate,integer_mass p _ (e.nonneg (by linarith [p.unit_small]))]
  exact e

theorem colWord_spec (j : I) : Rel (p.u/16) (S.b j ^ 2) (decode p (S.colWord j)) := by
  have e : Rel (p.u/16) (S.b j ^ 2) (S.cloud.approximate (S.y j) (-1)) := by
    refine ⟨sq_nonneg _,S.cloud.relative _ (S.y_grid j) (by norm_num) ?_
      (S.col_range j).1 (S.col_range j).2⟩
    rw [neg_one_mul,S.log_col]
  rw [colWord,Cloud.approximate,integer_mass p _ (e.nonneg (by linarith [p.unit_small]))]
  exact e

end Fourier.Fmm.Square
