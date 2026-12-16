import Fourier.WeakParticle

/-!
# Removing stationary matching wires at a moving cut

Starting with a pair of padded lists, restrict both to the labels that
survive the initial cancellation. Recomputing the weights on that
restriction gives precisely the corresponding submatrix of the full
local table. No assumption about the other coincidences is needed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open Triangular

variable {ι κ : Type} [LinearOrder ι] [LinearOrder κ] [Fintype ι] [Fintype κ]
  {d : Data ι ι} {e : Data κ κ} {f : κ → ι}

/-- The same labels index incoming and outgoing coordinates. On omitted
labels, the incoming and outgoing coordinates agree. -/
structure Deletion (d : Data ι ι) (e : Data κ κ) (f : κ → ι) : Prop where
  inj : Function.Injective f
  rows : Function.Injective d.q
  cols : Function.Injective d.p
  q : ∀ i, d.q (f i) = e.q i
  p : ∀ i, d.p (f i) = e.p i
  dropped : ∀ j, j ∉ Set.range f → d.p j = some (d.q j)

namespace Deletion
variable (h : Deletion d e f)
include h

omit [LinearOrder ι] [LinearOrder κ] [Fintype ι] [Fintype κ] in
theorem forced_row (i : κ) : d.forceOut (f i) ↔ e.forceOut i := by
  constructor
  · rintro ⟨j,hj⟩
    have mem : j ∈ Set.range f := by
      by_contra hn
      exact hn ⟨i,h.rows (Option.some.inj (hj.symm.trans (h.dropped j hn)))⟩
    obtain ⟨a,rfl⟩ := mem
    exact ⟨a, by rwa [h.p,h.q] at hj⟩
  · rintro ⟨a,ha⟩
    exact ⟨f a, by rwa [h.p,h.q]⟩

omit [LinearOrder ι] [LinearOrder κ] [Fintype ι] [Fintype κ] in
theorem forced_col (i : κ) : d.forceIn (f i) ↔ e.forceIn i := by
  constructor
  · rintro ⟨j,hj⟩
    have mem : j ∈ Set.range f := by
      by_contra hn
      exact hn ⟨i,h.cols (hj.trans (h.dropped j hn).symm)⟩
    obtain ⟨b,rfl⟩ := mem
    exact ⟨b, by rwa [h.p,h.q] at hj⟩
  · rintro ⟨b,hb⟩
    exact ⟨f b, by rwa [h.p,h.q]⟩

omit [LinearOrder κ] in
private theorem split (g : ι → ℝ) :
    (∏ j, g j) = (∏ a, g (f a)) * ∏ j ∈ (Finset.univ.image f)ᶜ, g j := by
  rw [← Finset.prod_mul_prod_compl (Finset.univ.image f) g, Finset.prod_image h.inj.injOn]

omit [LinearOrder κ] in
private theorem ratio (g t : ι → ℝ) (same : ∀ j, j ∉ Set.range f → g j = t j)
    (ne : ∀ j, t j ≠ 0) :
    (∏ j, g j) / ∏ j, t j = (∏ a, g (f a)) / ∏ a, t (f a) := by
  have hc : (∏ j ∈ (Finset.univ.image f)ᶜ, g j) = ∏ j ∈ (Finset.univ.image f)ᶜ, t j :=
    Finset.prod_congr rfl fun j hj => same j fun ⟨a,ha⟩ =>
      Finset.mem_compl.mp hj (Finset.mem_image.mpr ⟨a,Finset.mem_univ a,ha⟩)
  rw [h.split g, h.split t, hc, mul_div_mul_right _ _ (Finset.prod_ne_zero_iff.mpr
    (fun j _ => ne j))]

theorem row_sq (i : κ) : d.fullRowSq (f i) = e.fullRowSq i := by
  have same (j) (hj : j ∉ Set.range f) :
      reducedGap (d.q (f i)) (d.p j) = d.rowGap (f i) j := by
    have ne : f i ≠ j := fun he => hj ⟨i,he⟩
    simp [h.dropped j hj, reducedGap, rowGap, gap, h.rows.eq_iff, ne, ne.symm]
  rw [fullRowSq, h.ratio _ _ same (d.rowGap_ne h.rows _)]
  simp only [fullRowSq, rowGap, h.p, h.q, h.inj.eq_iff]

theorem col_sq (i : κ) : d.fullColSq (f i) = e.fullColSq i := by
  have same (j) (hj : j ∉ Set.range f) :
      reducedGap (d.q j) (d.p (f i)) = d.colGap (f i) j := by
    have ne : f i ≠ j := fun he => hj ⟨i,he⟩
    have nc : d.p (f i) ≠ some (d.q j) := by rw [← h.dropped j hj]; exact h.cols.ne ne
    rw [reducedGap, if_neg nc, colGap, if_neg ne, h.dropped j hj]
    cases d.p (f i) <;> rfl
  rw [fullColSq, mul_div_assoc, h.ratio _ _ same (d.colGap_ne h.cols _), fullColSq,
    mul_div_assoc]
  simp only [columnSign, colGap, h.p, h.q, h.inj.eq_iff]

/-- The exact matrix identity, including star and surviving ties. -/
theorem particle :
    d.normalized.particle.submatrix f f = e.normalized.particle := by
  ext i j
  have ho : d.normalized.forceOut (f i) ↔ e.normalized.forceOut i := h.forced_row i
  have hi : d.normalized.forceIn (f j) ↔ e.normalized.forceIn j := h.forced_col j
  simp only [Matrix.submatrix_apply, Data.particle, Matrix.of_apply, ho, hi]
  simp only [normalized, h.q, h.p, h.row_sq, h.col_sq]

end Deletion
end Fourier.SignedWindow.Data
