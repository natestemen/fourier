import Fourier.RibbonCauchy
import Fourier.FullResidue

/-!
# Unsquared spectator products determine the squared minor

Every selected gap cancels, including ties. Only products over
unselected coordinates remain. This is the magnitude formula before
identifying the common ribbon endpoints.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Triangular
open Finset Matrix

variable {h : ℕ} (q p α β r c : Fin h → ℝ) (t : ℝ → ℝ)

theorem prod_rowDiff :
    (∏ i, ∏ j, rowDiff q i j) = (vandermonde q).det * (vandermonde (-q)).det := by
  rw [Finset.prod_comm,vandermonde_pair]
  rfl

theorem prod_colDiff :
    (∏ i, ∏ j, colDiff (some ∘ p) i j) = (vandermonde p).det * (vandermonde (-p)).det := by
  rw [vandermonde_pair]
  simp only [colDiff,Function.comp_apply]
  exact Finset.prod_congr rfl fun i _ => Finset.prod_congr rfl fun j _ => by
    split_ifs <;> first | rfl | omega

theorem row_residue_product :
    (∏ i, unshiftedRowSq q (some ∘ p) r i) =
      (∏ i, r i) * denominator q p / ((vandermonde q).det * (vandermonde (-q)).det) := by
  simp only [unshiftedRowSq,Finset.prod_div_distrib,Finset.prod_mul_distrib,
    prod_rowDiff,denominator,Function.comp_apply]

theorem col_residue_product :
    (∏ j, unshiftedColSq q (some ∘ p) c j) =
      (∏ j, c j) * denominator q p / ((vandermonde p).det * (vandermonde (-p)).det) := by
  simp only [unshiftedColSq,Finset.prod_div_distrib,Finset.prod_mul_distrib,
    prod_colDiff,denominator,Function.comp_apply]
  rw [Finset.prod_comm (f := fun i j => reducedGap (q i) (some (p j)))]

theorem wired_square (iq : Function.Injective q) (ip : Function.Injective p)
    (d : ResidueData q (some ∘ p) α β r c t) :
    (wired q (some ∘ p) α β).det ^ 2 = (∏ i, r i) * ∏ j, c j := by
  rw [wired_residue q p α β r c t iq ip d,div_pow,mul_pow,mul_pow,mul_pow,
    ← Finset.prod_pow,← Finset.prod_pow]
  simp only [Real.sq_sqrt (d.rowNonneg _),Real.sq_sqrt (d.colNonneg _)]
  rw [row_residue_product,col_residue_product,vandermonde_neg q,vandermonde_neg p]
  have nq := Matrix.det_vandermonde_ne_zero_iff.mpr iq
  have np := Matrix.det_vandermonde_ne_zero_iff.mpr ip
  have nd := denominator_ne q p
  field_simp

theorem wired_magnitude (iq : Function.Injective q) (ip : Function.Injective p)
    (d : ResidueData q (some ∘ p) α β r c t) :
    (wired q (some ∘ p) α β).det ^ 2 = (∏ i, |r i|) * ∏ j, |c j| := by
  rw [← Finset.abs_prod,← Finset.abs_prod,← abs_mul,← wired_square q p α β r c t iq ip d,
    abs_of_nonneg (sq_nonneg _)]

end Fourier.Triangular

namespace Fourier.SignedWindow.Data
open Exterior Triangular

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {h : ℕ} (d : Data α β) (g : d.IntegerBoundary) (f : d.FullResidues)
  (Q : d.Out h) (P : d.In h) (p : Fin h → ℝ) (hp : d.cols P = some ∘ p)

include g f hp in
theorem block_magnitude :
    (d.block h Q P)^2 =
      (((∏ i, |d.rowSpectator Q P i|) * ∏ j, |d.colSpectator Q P j| : ℝ) : ℂ) := by
  have resid := d.selected_residues g f Q P
  have ip : Function.Injective (d.cols P) :=
    g.inputDistinct.comp (P.val.val.orderEmbOfFin P.val.property).injective
  have iq : Function.Injective (d.rows Q) :=
    g.injective.comp (Q.val.val.orderEmbOfFin Q.val.property).injective
  rw [hp] at resid ip
  rw [block_entry,hp,← Complex.ofReal_pow]
  exact congrArg Complex.ofReal (wired_magnitude _ _ _ _ _ _ _ iq
    (fun _ _ e => ip (congrArg some e)) resid)

include g f hp in
theorem block_sign (iq : StrictMono (d.rows Q)) (ip : StrictMono p) :
    d.block h Q P = (((-1 : ℝ) ^ (h.choose 2) * comparePhase (d.rows Q) p *
      |(d.block h Q P).re| : ℝ) : ℂ) := by
  have resid := d.selected_residues g f Q P
  rw [hp] at resid
  rw [block_entry,hp,Complex.ofReal_re]
  exact congrArg Complex.ofReal (signed_abs _ _ _ _ _ _ _ iq ip resid)

end Fourier.SignedWindow.Data
