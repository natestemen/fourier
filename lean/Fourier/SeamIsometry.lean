import Fourier.SeamSweep
import Fourier.WaveOrthogonality
import Fourier.FrontierEnds

/-!
# Isometry on every geometric seam

At the far edge the tableau waves are orthonormal. Propagating the
inner product backwards across the exact column identities shows that
every intermediate encoding, including its pending masks, is isometric.
This does not assume that the mask assignment is injective.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.Young.Cut

theorem sweepAt_parseval {m k N : ℕ} (e : N = m+k) (u v : Space m k) :
    (∑ l, conj (sweepAt e u l) * sweepAt e v l) = ∑ p, ∑ l, conj (u p l) * v p l := by
  subst N
  exact suffix_parseval _ _

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.StripSeed Edge

variable {g : Geometry} {r q j : ℕ} (signs : g.Opposite r q)
  (left : g.left = ⊥) (right : g.right = ⊥)

include left right in
theorem finishWave_orthogonal (x y : g.Cut (finalPath r q) []) :
    (∑ l, conj (finishWave x l) * finishWave y l) = if x = y then 1 else 0 := by
  have h := Seam.end_orthogonal ((g.lastSeam r q).symm x) ((g.lastSeam r q).symm y)
    left right
  rw [(g.lastSeam r q).symm.injective.eq_iff] at h
  exact h

include left right in
theorem finishWave_parseval (u v : g.Cut (finalPath r q) [] → ℂ) :
    (∑ l, conj (∑ x, u x * finishWave x l) * ∑ y, v y * finishWave y l) =
      ∑ x, conj (u x) * v x :=
  wave_parseval finishWave (finishWave_orthogonal left right) u v

theorem advance_parseval (hj : j < q) (v w : g.Seam r q j → ℂ) :
    (∑ y, conj (advance signs hj v y) * advance signs hj w y) =
      ∑ x, conj (v x) * w x := by
  unfold advance
  simp only [LinearMap.comp_apply]
  rw [columnMap_unitary]
  exact Equiv.sum_comp (g.openSeam r hj).symm (fun x => conj (v x) * w x)

include left right in
private theorem suffix_inner {j : ℕ} (hj : j ≤ q) (v w : g.Seam r q j → ℂ) :
    (∑ l, conj (Young.Cut.sweepAt (g.rank_rest hj) (encoded signs hj v) l) *
      Young.Cut.sweepAt (g.rank_rest hj) (encoded signs hj w) l) =
      ∑ x, conj (v x) * w x := by
  rcases hj.eq_or_lt with e | lt
  · subst j
    simp only [encoded, Young.Cut.sweepAt_sum, sweep_last]
    exact wave_parseval (fun x l => seamWave (n := g.rank q) x l)
      (fun x y => Seam.end_orthogonal x y left right) v w
  · have h := suffix_inner (j := j+1) lt (advance signs lt v) (advance signs lt w)
    simp only [← encoded_step signs right lt, consume_suffix,advance_parseval] at h
    exact h
termination_by q-j
decreasing_by omega

include left right in
theorem encoded_parseval (hj : j ≤ q) (v w : g.Seam r q j → ℂ) :
    (∑ p, ∑ l, conj (encoded signs hj v p l) * encoded signs hj w p l) =
      ∑ x, conj (v x) * w x := by
  rw [← Young.Cut.sweepAt_parseval (g.rank_rest hj),suffix_inner signs left right]

theorem encoded_one (hj : j ≤ q) (x : g.Seam r q j) :
    encoded signs hj (Pi.single x 1) = encodeSeam signs hj x := by
  simp [encoded,Pi.single_apply]

include left right in
theorem encodeSeam_orthogonal (hj : j ≤ q) (x y : g.Seam r q j) :
    (∑ p, ∑ l, conj (encodeSeam signs hj x p l) * encodeSeam signs hj y p l) =
      if x = y then 1 else 0 := by
  rw [← encoded_one signs hj x,← encoded_one signs hj y,encoded_parseval signs left right,
    Fintype.sum_eq_single x]
  · simp [Pi.single_apply]
  · intro i hi
    simp [hi]


include left right in
theorem seamWave_mass (x : g.Seam r q j) :
    (∑ l : Label (g.rank j), conj (seamWave x l) * seamWave x l) = 1 :=
  x.raw_mass left right

include left right in
/-- Distinct bit records with the same exterior diagram sequence
give orthogonal vectors of deletion masks. -/
theorem future_orthogonal (hj : j ≤ q) (x y : g.Seam r q j) (eq : x.shape = y.shape) :
    (∑ p, conj (future signs hj x p) * future signs hj y p) = if x = y then 1 else 0 := by
  rw [← encodeSeam_orthogonal signs left right hj]
  refine Finset.sum_congr rfl fun p _ => ?_
  have hw : ∀ l : Label (g.rank j), seamWave x l = seamWave y l := by
    intro l
    rw [seamWave,seamWave,eq]
  calc
    _ = (conj (future signs hj x p) * future signs hj y p) *
        ∑ l : Label (g.rank j), conj (seamWave y l) * seamWave y l := by
      rw [seamWave_mass left right,mul_one]
    _ = _ := by
      rw [Finset.mul_sum]
      refine Finset.sum_congr rfl fun l _ => ?_
      rw [encodeSeam,encodeSeam,hw l,map_mul]
      ring

include left right in
theorem future_norm (hj : j ≤ q) (x : g.Seam r q j) :
    (∑ p, conj (future signs hj x p) * future signs hj x p) = 1 := by
  rw [future_orthogonal signs left right hj x x rfl, if_pos rfl]

include left right in
theorem Seam.initial_empty (x : g.Seam r q 0) (i : ℕ) : x.shape i = ⊥ := by
  obtain ⟨y,rfl⟩ := (g.firstSeam r q).surjective x
  rw [firstSeam,transport_shapes]
  exact empty_table y left right i

include left right in
theorem future_initial (x y : g.Seam r q 0) :
    (∑ p, conj (future signs (Nat.zero_le q) x p) * future signs (Nat.zero_le q) y p) =
      if x = y then 1 else 0 :=
  future_orthogonal signs left right _ x y
    (funext fun i => (x.initial_empty left right i).trans (y.initial_empty left right i).symm)

def tableStart (left : g.left = ⊥) (right : g.right = ⊥) (r q : ℕ) :
    g.Table r q ≃ g.Seam r q 0 :=
  (tableEquiv left right r q).symm.trans (g.firstSeam r q)

def tableFuture (T : g.Table r q) : g.Pending q 0 → ℂ :=
  future signs (Nat.zero_le q) (tableStart left right r q T)

theorem tableFuture_orthogonal (T U : g.Table r q) :
    (∑ p, conj (tableFuture signs left right T p) * tableFuture signs left right U p) =
      if T = U then 1 else 0 := by
  rw [tableFuture,tableFuture,future_initial signs left right,
    (tableStart left right r q).injective.eq_iff]
  split_ifs <;> rfl

/-- Parseval on arbitrary complex superpositions of the actual tables. -/
theorem tableFuture_isometry (u v : g.Table r q → ℂ) :
    (∑ p, conj (∑ T, u T * tableFuture signs left right T p) *
      ∑ U, v U * tableFuture signs left right U p) = ∑ T, conj (u T) * v T :=
  wave_parseval (tableFuture signs left right) (tableFuture_orthogonal signs left right) u v

end Fourier.RectangleSchedule.Geometry
