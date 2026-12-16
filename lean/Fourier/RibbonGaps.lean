import Fourier.RibbonSpectators

/-!
# Magnitudes on the full geometric lists

Use the positive reduced absolute difference everywhere, setting a
matched difference to one. This lets us complete numerator products
even when a mandatory coordinate meets a mandatory coordinate.
-/

noncomputable section
open scoped Classical

namespace Fourier.DiagramWindow.Ribbon
open Exterior Triangular Finset YoungDiagram Young.StripSeed

def distance (a b : ℝ) : ℝ := |reducedGap a (some b)|

theorem distance_pos (a b : ℝ) : 0 < distance a b := by
  apply abs_pos.mpr
  unfold reducedGap
  split
  · exact one_ne_zero
  · exact gap_ne_zero (by assumption)

theorem distance_eq {a b : ℝ} (e : a ≠ b) : distance a b = |a - b| := by
  simp [distance,reducedGap,gap,e.symm]

theorem distance_comm (a b : ℝ) : distance a b = distance b a := by
  by_cases e : a = b
  · rw [e]
  rw [distance_eq e,distance_eq (Ne.symm e),abs_sub_comm]

theorem distance_shift (a b : ℝ) : distance (a-1) (b-1) = distance a b := by
  simp [distance,reducedGap,gap]

section

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {h : ℕ} (d : SignedWindow.Data α β) (g : d.IntegerBoundary)
  (Q : d.Out h) (P : d.In h)

def ratio (f : ℝ → ℝ) :=
  (∏ u ∈ P.val.valᶜ, optional f (d.p u)) / (∏ u ∈ Q.val.valᶜ, f (d.q u))

include g in
theorem row_ratio (i : Fin h) :
    |d.rowSpectator Q P i| = ratio d Q P (distance (d.rows Q i)) := by
  rw [SignedWindow.Data.rowSpectator,abs_div,Finset.abs_prod,Finset.abs_prod,ratio]
  congr 1
  · refine prod_congr rfl fun a _ => ?_
    cases e : d.p a <;> simp [optional,distance,reducedGap,gap,SignedWindow.Data.rows]
  · refine prod_congr rfl fun b _ => ?_
    simp [SignedWindow.Data.rowGap,distance,SignedWindow.Data.rows,reducedGap,gap,
      g.injective.eq_iff,eq_comm]

include g in
theorem col_ratio (p : Fin h → ℝ) (hp : d.cols P = some ∘ p) (j : Fin h) :
    |d.colSpectator Q P j| = (ratio d Q P (distance (p j)))⁻¹ := by
  have sel : d.p (word P.val j) = some (p j) := congrFun hp j
  rw [SignedWindow.Data.colSpectator,abs_div,abs_mul,Finset.abs_prod,Finset.abs_prod,
    SignedWindow.Data.columnSign,sel,if_neg (by simp),abs_neg,abs_one,one_mul,ratio,inv_div]
  congr 1
  · refine prod_congr rfl fun b _ => ?_
    rw [distance_comm]
    rfl
  · refine prod_congr rfl fun a ha => ?_
    have ne : word P.val j ≠ a := fun e => (mem_compl.mp ha)
      (e ▸ P.val.val.orderEmbOfFin_mem P.val.property j)
    rw [SignedWindow.Data.colGap,if_neg ne,sel]
    cases ea : d.p a with
    | none => simp [optional]
    | some z =>
      have n : z ≠ p j := fun e => ne (g.inputDistinct (by rw [sel,ea,e]))
      rw [optional,distance_eq n.symm,abs_sub_comm]

end

variable {K R S B : YoungDiagram} {h : ℕ}

theorem low_product (v : Valid .vertical K R) (len : R.card = K.card + h) (f : ℝ → ℝ) :
    (∏ i, f (v.labels len i)) = ∏ j ∈ active K R, f (low K j) := by
  rw [v.prod_labels]
  have eq (i j : ℕ) (mem : (i,j) ∈ R.cells \ K.cells) : j = K.rowLen i := by
    simp only [mem_sdiff,mem_cells,mem_iff_lt_rowLen] at mem
    have := vertical_iff.mp v i
    omega
  refine prod_bij (fun d _ => d.1) ?_ ?_ ?_ ?_
  · rintro ⟨i,j⟩ mem
    simp only [mem_sdiff,mem_cells,mem_iff_lt_rowLen] at mem
    rw [active_iff]
    dsimp
    omega
  · rintro ⟨i,j⟩ mem ⟨k,l⟩ mem' rfl'
    change i = k at rfl'
    subst k
    rw [eq i j mem,eq i l mem']
  · intro i hi
    exact ⟨(i,K.rowLen i),mem_sdiff.mpr
      ⟨mem_iff_lt_rowLen.mpr ((active_iff _ _ _).mp hi),
        fun m => (lt_irrefl _) (mem_iff_lt_rowLen.mp m)⟩,rfl⟩
  · rintro ⟨i,j⟩ mem
    change f (((j : ℤ) - i : ℤ) : ℝ) = f (low K i)
    rw [eq i j mem]
    rfl

theorem high_product (v : Valid .vertical S B) (len : B.card = S.card+h) (f : ℝ → ℝ) :
    (∏ i, f (v.labels len i)) = ∏ j ∈ active S B, f ((high B j : ℝ) - 1) := by
  rw [low_product]
  refine prod_congr rfl fun i hi => ?_
  have eq : high B i = low S i + 1 := by
    unfold high low
    rw [vertical_rows v i,if_pos hi]
    omega
  simp [eq]

end Fourier.DiagramWindow.Ribbon
