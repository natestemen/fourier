import Fourier.PanelExpansion

/-!
# Exact return to the compressed destination states

The central exchange of the entire compressed register is a linear
combination of inverse destination rectangles. Every term uses the
original virtual chain and virtual prefix vector. The coefficients
are precisely the normalized Young overlaps on the image.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Colors

variable {n k : ℕ} {ι R J : Type} [Fintype J] (F : Colors n k ι) (D : Fin (n+k) → R)

theorem read_sum (a : J → ℂ) (z : J → Label (n+k) → ℂ) :
    F.read D (∑ j, a j • z j) = ∑ j, a j • F.read D (z j) := by
  funext T l
  simp only [read,reverse_eq,map_sum,map_smul,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    Finset.mul_sum,mul_left_comm]

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (T : Fill h.right) (w : Root)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)

include left right pos pos' neg neg' in
theorem pair_expansion :
    x.virtualSeries.seed w (x.imageSeries.moved (x.imageSeries.physical Z).perm (singleRoot T)) =
      ∑ y : x.Fixed h, x.coefficient E T y •
        (y.val.imageAt E.total_eq).pair (y.val.virtualAt E.total_eq) (singleRoot T) w := by
  have sg (j : ℕ) (hj : j < q) := (neg' j hj).trans (neg j hj).symm
  have same (y : x.Fixed h) (A : Shape (total g q)) (U : Tableau A) :
      (y.val.virtualAt E.total_eq).wave w U = x.virtualSeries.wave w U :=
    (y.val.virtualAt E.total_eq).agree_wave x.virtualSeries sg y.property w U
  funext l
  obtain ⟨A,U,V⟩ := l
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Series.pair,Series.seed,Series.payload,
    same,← mul_assoc,← Finset.sum_mul]
  by_cases shape : A = x.virtualSeries.top
  · subst A
    exact congrArg (· * x.virtualSeries.wave w V)
      (congrFun (x.full_expansion E T left right pos pos' sg) U).symm
  · have ne : A.val ≠ x.virtualSeries.D q := fun e => shape (Subtype.ext e)
    have off : x.virtualSeries.wave w V = 0 := by
      rw [Series.wave,chainAmp,rowWave_other _ _ _ V ne,zero_mul]
    rw [off,mul_zero,mul_zero]

include left right pos pos' neg neg' in
theorem compressed_expansion (s : g.Opposite r q) (t : h.Opposite r q) :
    let F := x.pendingColors
    let X := x.imageSeries
    let D := X.transported Z
    F.central (X.alignment Z).bands (X.order Z)
      (F.compress X.labels (x.inverseState s (singleRoot T) w)) =
      ∑ y : x.Fixed h, x.coefficient E T y •
        F.compress D (y.val.inverseAt (E.ranks _ (Nat.zero_le q)) E.rest_eq t (singleRoot T) w) := by
  let F := x.pendingColors
  let X := x.imageSeries
  let D := X.transported Z
  have central : F.central (X.alignment Z).bands (X.order Z)
      (F.read X.labels (X.pair x.virtualSeries (singleRoot T) w)) =
      F.read D (Young.Cut.left (X.physical Z).perm (X.pair x.virtualSeries (singleRoot T) w)) :=
    F.central_eq _ _ (X.horizontal _ X.labels_within pos _ _)
      (x.virtualSeries.alternating x.virtual_start neg _ _) (X.ordered_output Z)
  rw [x.inverse_eq]
  change F.central _ _ (F.read X.labels (X.pair x.virtualSeries (singleRoot T) w)) = _
  rw [central,X.seed_motion,x.pair_expansion E T w left right pos pos' neg neg',F.read_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [y.val.inverseAt_eq _ _ _ _ _ E.total_eq]
  rfl

end Fourier.RectangleSchedule.Geometry.Seam
