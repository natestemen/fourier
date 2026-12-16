import Fourier.RibbonGaps

/-!
# Signed minors of the strictly interlaced square transform

The numerator factors depend on one exterior label each. The sign
and the absolute denominator are products of pairwise comparisons
and distances on the two short lists.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Cauchy.Square
open Exterior Triangular Matrix DiagramWindow.Ribbon

variable {v : ℕ}

private theorem formula (q p a b : Fin v → ℝ) (iq : StrictMono q)
    (e : ∀ i j, p j ≠ q i) :
    (wired q (some ∘ p) a b).det =
      (-1 : ℝ) ^ v.choose 2 * comparePhase q p *
      (((∏ i, a i) * (vandermonde q).det) * ((∏ j, b j) * (vandermonde p).det) /
        (∏ i, ∏ j, distance (q i) (p j))) := by
  have nr (i) : ¬ forcedRow q (some ∘ p) i :=
    fun ⟨j,h⟩ => e i j (Option.some.inj h)
  have nc (j) : ¬ forcedCol q (some ∘ p) j :=
    fun ⟨i,h⟩ => e i j (Option.some.inj h)
  have cs : (∏ j, columnScale q (some ∘ p) j) = (denominator q p)⁻¹ := by
    rw [denominator,Finset.prod_comm]
    simp [columnScale,reducedGap,e,bare,gap,Finset.prod_inv_distrib]
  have gap : (∏ i, ∏ j, distance (q i) (p j)) = |denominator q p| := by
    simp only [distance,denominator,Finset.abs_prod]
  have inv : (comparePhase q p)⁻¹ = comparePhase q p :=
    inv_eq_of_mul_eq_one_right (by rw [← sq,compare_sq])
  rw [wired_cauchy _ _ _ _ iq.injective,vandermonde_neg,gap,abs_denominator]
  simp only [rowWeight,colWeight,nr,nc,ite_false,Finset.prod_mul_distrib,cs,
    div_eq_mul_inv,mul_inv,inv]
  ring_nf
  rw [compare_sq,mul_one]

variable {I : Type} [LinearOrder I] [Fintype I] (x y : I → ℝ)
  (Q P : Basis I v)

def upperMinor :=
  (∏ i, Real.sqrt (rowSq x y (word Q i))) * (vandermonde (x ∘ word Q)).det

def lowerMinor :=
  (∏ j, Real.sqrt (colSq x y (word P j))) * (vandermonde (y ∘ word P)).det

def cross :=
  ∏ i, ∏ j, distance (x (word Q i)) (y (word P j))

variable {x y} (u : Strict x y)

include u

theorem Strict.upper_pos : 0 < upperMinor x y Q :=
  mul_pos (Finset.prod_pos fun _ _ => Real.sqrt_pos.mpr (u.row_pos _))
    (vandermonde_pos (u.upper.comp (Q.val.orderEmbOfFin Q.property).strictMono))

theorem Strict.lower_pos : 0 < lowerMinor x y P :=
  mul_pos (Finset.prod_pos fun _ _ => Real.sqrt_pos.mpr (u.col_pos _))
    (vandermonde_pos (u.sorted.comp (P.val.orderEmbOfFin P.property).strictMono))

omit u [Fintype I] in
theorem cross_pos : 0 < cross x y Q P :=
  Finset.prod_pos fun _ _ => Finset.prod_pos fun _ _ => distance_pos _ _

theorem Strict.minor :
    compound v (transform x y) Q P =
      (((-1 : ℝ) ^ v.choose 2 * comparePhase (x ∘ word Q) (y ∘ word P) *
        (upperMinor x y Q * lowerMinor x y P / cross x y Q P) : ℝ) : ℂ) := by
  let q := x ∘ word Q
  let p := y ∘ word P
  let a := fun i => Real.sqrt (rowSq x y (word Q i))
  let b := fun j => Real.sqrt (colSq x y (word P j))
  have e (i j) : p j ≠ q i := (u.apart _ _).symm
  have sub : (transform x y).submatrix (word Q) (word P) =
      Complex.ofRealHom.mapMatrix (wired q (some ∘ p) a b) := by
    ext i j
    have nr : ¬ forcedRow q (some ∘ p) i := fun ⟨t,h⟩ => e i t (Option.some.inj h)
    have nc : ¬ forcedCol q (some ∘ p) j := fun ⟨t,h⟩ => e t j (Option.some.inj h)
    change ((a i * b j / (q i - p j) : ℝ) : ℂ) = ((wired q (some ∘ p) a b i j : ℝ) : ℂ)
    simp [wired,nr,nc,kernel,bare,e,div_eq_mul_inv,mul_assoc]
  rw [compound,Matrix.of_apply,sub, ← RingHom.map_det,
    formula q p a b (u.upper.comp (Q.val.orderEmbOfFin Q.property).strictMono) e]
  rfl

end Fourier.Cauchy.Square
