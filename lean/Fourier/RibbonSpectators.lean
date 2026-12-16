import Fourier.RibbonMagnitude
import Fourier.RibbonLabels

/-!
# Restoring the blocked pairs in spectator products

The quotient of the two complementary products can be tested against
any nonzero function. At a deleted boundary position both factors are
the same, so inserting them contributes one. The star also contributes
one. Each remaining unchosen entry then uses only its outer diagram.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Exterior Boundary Finset

def optional (f : ℝ → ℝ) : Option ℝ → ℝ
  | none => 1
  | some x => f x

def leftList (K R : YoungDiagram) (N : ℕ) (f : ℝ → ℝ) :=
  ∏ i ∈ range N \ active K R, f ((low K i : ℝ) - 1)

def rightList (B S : YoungDiagram) (N : ℕ) (f : ℝ → ℝ) :=
  ∏ i ∈ range (N+1) \ active S B, f (high B i)

private def leftTerm (K R : YoungDiagram) (f : ℝ → ℝ) : ℕ → ℝ
  | 0 => 1
  | i+1 => if i ∈ active K R then 1 else f ((low K i : ℝ) - 1)

private def rightTerm (B S : YoungDiagram) (f : ℝ → ℝ) (i : ℕ) :=
  if i ∈ active S B then 1 else f (high B i)

variable {K R S B : YoungDiagram} {h : ℕ} (c : Compatible R S)
  (P : (nodes c).table.normalized.In h) (Q : (nodes c).table.normalized.Out h)
  (v : Vertical K R) (w : Horizontal K S) (a : Horizontal R B) (b : Vertical S B)
  (ep : (incoming c h P).val = K) (eq : (outgoing c h Q).val = B)
  (f : ℝ → ℝ) (nz : ∀ z, f z ≠ 0)

include v ep in
private theorem left_term (u : (nodes c).Label) :
    (if u ∈ P.val.val then 1 else optional f ((nodes c).table.normalized.p u)) =
      leftTerm K R f (key c u) := by
  let i := (OrderDual.ofDual u).val
  change (if u ∈ P.val.val then 1 else optional f ((nodes c).rawCol i)) =
      leftTerm K R f i.val
  have keyi : key c u = i.val := rfl
  generalize i = j at keyi ⊢
  cases j using Fin.cases with
  | zero => simp [Nodes.rawCol,optional,leftTerm]
  | succ j =>
    have sel := incoming_row c P u j.val keyi
    rw [ep] at sel
    have row := vertical_iff.mp v j.val
    simp only [Nodes.rawCol,Fin.cases_succ,optional,Fin.val_succ,leftTerm,active_iff,sel]
    split
    · rw [if_pos (by omega)]
    · rw [if_neg (by omega)]
      congr 1
      change (((R.rowLen j.val : ℤ) - j.val - 1 : ℤ) : ℝ) = _
      rw [Int.cast_sub,Int.cast_one]
      congr 2
      unfold low
      omega

include b eq in
private theorem right_term (u : (nodes c).Label) :
    (if u ∈ Q.val.val then 1 else f ((nodes c).table.normalized.q u)) =
      rightTerm B S f (key c u) := by
  have sel := outgoing_row c Q u
  rw [eq] at sel
  have row := vertical_iff.mp b (key c u)
  change (if u ∈ Q.val.val then 1 else f (high S (key c u))) = _
  simp only [sel,rightTerm,active_iff]
  split
  · rw [if_pos (by omega)]
  · rw [if_neg (by omega)]
    rw [show high B (key c u) = high S (key c u) by unfold high; omega]

include c v w a b nz in
private theorem inactive {i : ℕ} (no : ¬ Active R S i) :
    leftTerm K R f i / rightTerm B S f i = 1 := by
  cases i with
  | zero => exact (no trivial).elim
  | succ i =>
    change ¬ S.rowLen (i+1) < R.rowLen i at no
    have tie : R.rowLen i = S.rowLen (i+1) := le_antisymm (not_lt.mp no) (c i).2
    have l := ((valley_iff v).mp w).2.2 i tie
    have r := ((peak_iff b).mp a).2.2 i tie
    have e : high B (i+1) = low K i - 1 := by unfold high low; omega
    simp only [leftTerm,rightTerm,active_iff,l,r,lt_self_iff_false,ite_false,e,Int.cast_sub,
      Int.cast_one]
    exact div_self (nz _)

private theorem product_keys (g : ℕ → ℝ) (rest : ∀ i, ¬ Active R S i → g i = 1) :
    (∏ u, g (key c u)) = ∏ i ∈ range (R.card + S.card + 1), g i := by
  let J := (range (R.card + S.card + 1)).filter (Active R S)
  trans ∏ i ∈ J, g i
  · refine prod_bij (fun u _ => key c u) (fun u _ =>
      mem_filter.mpr ⟨mem_range.mpr (Nat.lt_succ_of_le (active_bound (key_active c u))),
        key_active c u⟩) (fun _ _ _ _ e => key_injective c e) ?_ (fun _ _ => rfl)
    intro i hi
    obtain ⟨u,hu⟩ := exists_key c (mem_filter.mp hi).2
    exact ⟨u,mem_univ _,hu⟩
  · exact prod_subset (filter_subset _ _) (fun i hi hn => rest i fun a =>
      hn (mem_filter.mpr ⟨hi,a⟩))

private theorem compl_prod {I : Type} [Fintype I] [DecidableEq I] (U : Finset I) (g : I → ℝ) :
    (∏ i ∈ Uᶜ, g i) = ∏ i, if i ∈ U then 1 else g i := by
  rw [show Uᶜ = univ.filter (fun i => i ∉ U) by ext; simp, prod_filter]
  simp only [ite_not]

include v w a b ep eq nz in
theorem complement_ratio :
    (∏ u ∈ P.val.valᶜ, optional f ((nodes c).table.normalized.p u)) /
      (∏ u ∈ Q.val.valᶜ, f ((nodes c).table.normalized.q u)) =
      leftList K R (R.card+S.card) f / rightList B S (R.card+S.card) f := by
  rw [compl_prod,compl_prod,← prod_div_distrib]
  simp_rw [left_term c P v ep f,right_term c Q b eq f]
  rw [product_keys c (fun i => leftTerm K R f i / rightTerm B S f i)
    (fun _ hn => inactive c v w a b f nz hn),prod_div_distrib,prod_range_succ']
  simp only [leftTerm,rightTerm,mul_one]
  congr 1
  · rw [leftList,sdiff_eq_filter,prod_filter]
    apply prod_congr rfl
    intro i _
    simp only [ite_not]
  · rw [rightList,sdiff_eq_filter,prod_filter]
    apply prod_congr rfl
    intro i _
    simp only [ite_not]

end Fourier.DiagramWindow.Ribbon
