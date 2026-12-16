import Fourier.PanelOutput

/-!
# The compressed destination code is an isometry

A normalized virtual root gives an orthonormal inverse rectangle
family in the routed table coordinates. The ambient active tableau
and table registers therefore determine the destination rectangle
input uniquely.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r n k : ℕ} {Z : Plan r}

def openAt (en : h.rank 0 = n) (ek : h.rest q 0 = k) (t : h.Opposite r q)
    (z w : Root) (v : h.OpenInput r q → ℂ) : Young.Cut.Space n k := by
  subst n k
  exact openStart t z w v

theorem openAt_sum (en : h.rank 0 = n) (ek : h.rest q 0 = k) (t : h.Opposite r q)
    (z w : Root) (v : h.OpenInput r q → ℂ) :
    openAt en ek t z w v = ∑ y : h.Seam r q q, rectangle t v (h.lastSeam r q y) •
      y.inverseAt en ek t z w := by
  subst n k
  change openStart t z w v = ∑ y : h.Seam r q q, rectangle t v (h.lastSeam r q y) •
    y.inverseState t z w
  have split : (rectangle t).symm (∑ y : h.Seam r q q,
      rectangle t v (h.lastSeam r q y) • (Pi.single (h.lastSeam r q y) 1 : h.OpenOutput r q → ℂ)) = v := by
    apply (rectangle t).injective
    rw [LinearEquiv.apply_symm_apply]
    funext u
    obtain ⟨y,rfl⟩ := (h.lastSeam r q).surjective u
    simp [Pi.single_apply,(h.lastSeam r q).injective.eq_iff]
  conv_lhs => rw [← split]
  simp only [Seam.inverseState,openStart,openEncoded,map_sum,map_smul,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul,Finset.sum_smul,Finset.smul_sum,mul_smul]
  rw [Finset.sum_comm]

namespace Seam

theorem inverseAt_inner (u y : h.Seam r q q) (en : h.rank 0 = n) (ek : h.rest q 0 = k)
    (t : h.Opposite r q) (z w : Root) :
    (∑ a, ∑ l, conj (u.inverseAt en ek t z w a l) * y.inverseAt en ek t z w a l) =
      if u = y then rootDot h.right z z * rootDot h.left w w else 0 := by
  subst n k
  have col (v : h.Seam r q q) (l : Label (h.rank q)) :
      Young.Cut.sweepAt (h.rank_rest (Nat.zero_le q)) (v.inverseState t z w) l =
        openFinish z w (h.lastSeam r q v) l := by
    rw [inverseState,open_rectangle,LinearEquiv.apply_symm_apply]
    simp [Pi.single_apply]
  rw [← Young.Cut.sweepAt_parseval (h.rank_rest (Nat.zero_le q))]
  simp only [inverseAt,col,openFinish_inner,(h.lastSeam r q).injective.eq_iff]

variable (x : g.Seam r q q) (E : Exchanged g h Z q)
    (t : h.Opposite r q) (T : Fill h.right) (w : Root)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (unit : rootDot h.left w w = 1)

def encoded (v : h.OpenInput r q → ℂ) :=
  x.pendingColors.compress (x.imageSeries.transported Z)
    (openAt (E.ranks _ (Nat.zero_le q)) E.rest_eq t (singleRoot T) w v)

def frame (y : h.Seam r q q) :=
  x.pendingColors.compress (x.imageSeries.transported Z)
    (y.inverseAt (E.ranks _ (Nat.zero_le q)) E.rest_eq t (singleRoot T) w)

theorem encoded_sum (v : h.OpenInput r q → ℂ) :
    x.encoded E t T w v = ∑ y, rectangle t v (h.lastSeam r q y) • x.frame E t T w y := by
  rw [encoded,openAt_sum]
  funext U l
  simp only [frame,Colors.compress,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    Finset.mul_sum,mul_left_comm]

include pos' neg' unit in
theorem frame_inner (u y : h.Seam r q q) :
    (∑ U, ∑ l, conj (x.frame E t T w u U l) * x.frame E t T w y U l) =
      if u = y then 1 else 0 := by
  let F := x.pendingColors
  let D := x.imageSeries.transported Z
  let z := fun v : h.Seam r q q =>
    (v.imageAt E.total_eq).pair (v.virtualAt E.total_eq) (singleRoot T) w
  have eq (v : h.Seam r q q) : x.frame E t T w v = F.read D (z v) := by
    rw [frame,v.inverseAt_eq _ _ _ _ _ E.total_eq]
    rfl
  have hz (v : h.Seam r q q) : Horizontal D (z v) :=
    (v.imageAt E.total_eq).horizontal _ (x.imageSeries.destination_within _ Z
      (x.old_cut v E) (x.lengths v E)) pos' _ _
  have az (v : h.Seam r q q) : F.Alternating (z v) :=
    x.virtualSeries.alt_transport (v.virtualAt E.total_eq) x.virtual_start
      (x.common_cuts v E) neg' _ _
  rw [eq,eq,F.read_parseval D (x.imageSeries.ordered_output Z) (hz u) (hz y) (az u) (az y)]
  have e := u.inverseAt_inner y (E.ranks _ (Nat.zero_le q)) E.rest_eq t (singleRoot T) w
  rw [u.inverseAt_eq _ _ _ _ _ E.total_eq,y.inverseAt_eq _ _ _ _ _ E.total_eq,
    ← Young.Cut.suffix_parseval,Young.Cut.suffix_reverse,Young.Cut.suffix_reverse,
    rootDot_single,if_pos rfl,unit,one_mul] at e
  exact e

end Seam
end Fourier.RectangleSchedule.Geometry
