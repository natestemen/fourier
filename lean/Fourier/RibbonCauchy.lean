import Fourier.ClearedCauchy
import Fourier.WindowResidue

/-!
# The sign of an ordinary-column minor

Each selected tie contributes a positive unit, so only strict
comparisons of row and column contents enter the phase. The two
split residue factors at a tie cancel before the determinant is
evaluated.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Triangular
open Finset Matrix

variable {h : ℕ}

theorem reversal (h : ℕ) :
    (∏ i : Fin h, ∏ j : Fin h, if i < j then (-1 : ℝ) else 1) =
      (-1 : ℝ) ^ (h.choose 2) := by
  induction h with
  | zero => simp
  | succ h ih =>
    rw [Fin.prod_univ_castSucc]
    simp_rw [Fin.prod_univ_castSucc (n := h)]
    simp only [Fin.castSucc_lt_castSucc_iff, Fin.castSucc_lt_last, ite_true,
      not_lt.mpr (Fin.le_last _), ite_false,Finset.prod_const_one,mul_one]
    rw [Finset.prod_mul_distrib,ih,Finset.prod_const,Finset.card_univ,Fintype.card_fin,
      Nat.choose_succ_succ' h 1,Nat.choose_one_right,pow_add,mul_comm]

theorem vandermonde_neg (q : Fin h → ℝ) :
    (vandermonde (-q)).det = (-1 : ℝ) ^ (h.choose 2) * (vandermonde q).det := by
  rw [det_vandermonde,det_vandermonde,prod_upper,prod_upper,← reversal,
    ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  simp only [Pi.neg_apply]
  split <;> ring

theorem vandermonde_pos {q : Fin h → ℝ} (hq : StrictMono q) : 0 < (vandermonde q).det := by
  rw [det_vandermonde]
  exact Finset.prod_pos fun i _ => Finset.prod_pos fun j hj => sub_pos.mpr (hq (mem_Ioi.mp hj))

variable (q p α β r c : Fin h → ℝ) (t : ℝ → ℝ)

private theorem split_ties {u : Fin h → Option ℝ} (iq : Function.Injective q)
    (ip : Function.Injective u) (ht : ∀ x, t x ≠ 0) :
    (∏ i, rowWeight q u α i) * (∏ j, if forcedCol q u j then 1 else β j) =
      (∏ i, splitRow q u α t i) * ∏ j, splitCol q u β t j := by
  obtain ⟨ρ,hρ⟩ := exists_pairing q u iq ip
  rw [← Equiv.prod_comp ρ (splitCol q u β t),
    ← Equiv.prod_comp ρ (fun j => if forcedCol q u j then 1 else β j),
    ← Finset.prod_mul_distrib,← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => ?_
  by_cases hm : u (ρ i) = some (q i)
  · have hr : forcedRow q u i := ⟨ρ i,hm⟩
    have hc : forcedCol q u (ρ i) := ⟨i,hm⟩
    simp only [splitRow,splitCol,rowWeight,if_pos hr,if_pos hc,hm,Option.getD_some,
      mul_inv_cancel₀ (ht _),one_mul]
  · have hr : ¬ forcedRow q u i := by
      rintro ⟨j,hj⟩
      exact hm (by rw [hρ i j hj,hj])
    have hc : ¬ forcedCol q u (ρ i) := by
      rintro ⟨a,ha⟩
      have hi := ρ.injective (hρ a (ρ i) ha)
      exact hm (by rwa [hi] at ha)
    simp [splitRow,splitCol,rowWeight,hr,hc]

def denominator := ∏ i, ∏ j, reducedGap (q i) (some (p j))

theorem denominator_ne : denominator q p ≠ 0 := by
  apply Finset.prod_ne_zero_iff.mpr
  intro i _
  apply Finset.prod_ne_zero_iff.mpr
  intro j _
  unfold reducedGap
  split
  · exact one_ne_zero
  · exact gap_ne_zero (by assumption)

theorem wired_residue (iq : Function.Injective q) (ip : Function.Injective p)
    (d : ResidueData q (some ∘ p) α β r c t) :
    (wired q (some ∘ p) α β).det =
      ((∏ i, Real.sqrt (unshiftedRowSq q (some ∘ p) r i)) *
       (∏ j, Real.sqrt (unshiftedColSq q (some ∘ p) c j))) *
      (vandermonde q).det * (vandermonde (-p)).det / denominator q p := by
  have scale : (∏ j, columnScale q (some ∘ p) j) = (denominator q p)⁻¹ := by
    rw [denominator,Finset.prod_comm]
    simp only [← Finset.prod_inv_distrib,columnScale,reducedGap,Function.comp_apply]
    refine Finset.prod_congr rfl fun j _ => Finset.prod_congr rfl fun i _ => ?_
    split <;> simp [gap,bare]
  have it : Function.Injective (some ∘ p) := fun i j e => ip (Option.some.inj e)
  rw [wired_cauchy q p α β iq]
  simp only [colWeight,Finset.prod_mul_distrib,scale]
  rw [← mul_assoc,split_ties q α β t iq it d.scale]
  simp only [d.row,d.col]
  ring

def comparePhase := ∏ i, ∏ j, if q i < p j then (-1 : ℝ) else 1

theorem abs_denominator : |denominator q p| = comparePhase q p * denominator q p := by
  simp only [denominator,comparePhase,Finset.abs_prod,← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => Finset.prod_congr rfl fun j _ => ?_
  rcases lt_trichotomy (q i) (p j) with lt|eq|gt
  · simp [reducedGap,gap,Ne.symm lt.ne,lt,abs_of_neg (sub_neg.mpr lt)]
  · simp [reducedGap,eq]
  · simp [reducedGap,gap,gt.ne,not_lt.mpr gt.le,abs_of_pos (sub_pos.mpr gt)]

theorem compare_sq : (comparePhase q p)^2 = 1 := by
  simp only [comparePhase,← Finset.prod_pow]
  apply Finset.prod_eq_one
  intro i _
  apply Finset.prod_eq_one
  intro j _
  split <;> norm_num

theorem signed_abs (hq : StrictMono q) (hp : StrictMono p)
    (d : ResidueData q (some ∘ p) α β r c t) :
    (wired q (some ∘ p) α β).det =
      (-1 : ℝ) ^ (h.choose 2) * comparePhase q p * |(wired q (some ∘ p) α β).det| := by
  rw [wired_residue q p α β r c t hq.injective hp.injective d,vandermonde_neg]
  have aq : 0 ≤ ∏ i, Real.sqrt (unshiftedRowSq q (some ∘ p) r i) :=
    Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _
  have ap : 0 ≤ ∏ j, Real.sqrt (unshiftedColSq q (some ∘ p) c j) :=
    Finset.prod_nonneg fun _ _ => Real.sqrt_nonneg _
  rw [abs_div,abs_mul,abs_of_nonneg (mul_nonneg (mul_nonneg aq ap) (vandermonde_pos hq).le),
    abs_mul,abs_pow,abs_neg,abs_one,one_pow,one_mul,abs_of_pos (vandermonde_pos hp),
    abs_denominator,div_mul_eq_div_div,div_eq_mul_inv]
  have eq : (comparePhase q p)⁻¹ = comparePhase q p :=
    inv_eq_of_mul_eq_one_right (by rw [← sq,compare_sq])
  simp only [div_eq_mul_inv,eq]
  ring_nf
  rw [compare_sq,mul_one]

end Fourier.Triangular
