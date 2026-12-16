import Fourier.SeamIsometry
import Fourier.ClosedFourier

/-!
# Adjoint and projection formulas for the restricted Fourier transform

The initial and final maps synthesize orthonormal families in the
permutation and tableau spaces. Their adjoints extract the corresponding
coordinates from arbitrary ambient inputs. The full Young transform
takes one orthogonal projection to the other.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry

namespace Wave

variable {I J : Type} [Fintype I] [Fintype J] (W : I → J → ℂ)

def synth : (I → ℂ) →ₗ[ℂ] (J → ℂ) where
  toFun u j := ∑ i, u i * W i j
  map_add' u v := by ext; simp [add_mul,Finset.sum_add_distrib]
  map_smul' a u := by ext; simp [mul_assoc,Finset.mul_sum]

def read : (J → ℂ) →ₗ[ℂ] (I → ℂ) where
  toFun f i := ∑ j, conj (W i j) * f j
  map_add' u v := by ext; simp [mul_add,Finset.sum_add_distrib]
  map_smul' a u := by ext; simp [mul_left_comm,Finset.mul_sum]

def project : (J → ℂ) →ₗ[ℂ] (J → ℂ) := (synth W).comp (read W)

theorem adjoint (u : I → ℂ) (f : J → ℂ) :
    (∑ j, conj (synth W u j) * f j) = ∑ i, conj (u i) * read W f i := by
  change (∑ j, conj (∑ i, u i * W i j) * f j) =
    ∑ i, conj (u i) * ∑ j, conj (W i j) * f j
  simp only [map_sum,map_mul,Finset.sum_mul,Finset.mul_sum,mul_assoc]
  rw [Finset.sum_comm]

theorem self_adjoint (u v : J → ℂ) :
    (∑ j, conj (project W u j) * v j) = ∑ j, conj (u j) * project W v j := by
  rw [project,LinearMap.comp_apply,adjoint]
  have e := congrArg (conj : ℂ → ℂ) (adjoint W (read W v) u)
  simpa only [map_sum,map_mul,starRingEnd_self_apply,mul_comm,LinearMap.comp_apply] using e.symm

variable [DecidableEq I]

def Orthonormal : Prop := ∀ i k, (∑ j, conj (W i j) * W k j) = if i = k then 1 else 0

omit [Fintype J] in
theorem synth_one (x : I) : synth W (Pi.single x 1) = W x := by
  funext j
  change ∑ i : I, ((Pi.single x 1 : I → ℂ) i) * W i j = _
  simp [Pi.single_apply]

variable {W}

theorem Orthonormal.extract (h : Orthonormal W) (u : I → ℂ) : read W (synth W u) = u := by
  funext i
  have e := (adjoint W (Pi.single i 1) (synth W u)).symm.trans
    (wave_parseval W h (Pi.single i 1) u)
  simpa [Pi.single_apply] using e

theorem Orthonormal.idempotent (h : Orthonormal W) (u : J → ℂ) :
    project W (project W u) = project W u := by
  rw [project,LinearMap.comp_apply,LinearMap.comp_apply,h.extract]

theorem Orthonormal.fixed (h : Orthonormal W) (u : J → ℂ) :
    project W u = u ↔ ∃ v, synth W v = u := by
  refine ⟨fun e => ⟨read W u,e⟩,?_⟩
  rintro ⟨v,rfl⟩
  rw [project,LinearMap.comp_apply,h.extract]

end Wave

open Young Wave

variable {g : Geometry} {r q : ℕ} (signs : g.Opposite r q)
  (left : g.left = ⊥) (right : g.right = ⊥)

def inputWave (x : g.Cut (initial r q) (cells r q)) (p : GroupN (g.rank q)) : ℂ :=
  future signs (Nat.zero_le q) (g.firstSeam r q x)
    (Young.Cut.deletions (rank_empty left) (g.rank_rest (Nat.zero_le q)) p)

include right in
theorem inputWave_orthogonal : Wave.Orthonormal (inputWave signs left) := by
  intro x y
  let d := Young.Cut.deletions (rank_empty left) (g.rank_rest (Nat.zero_le q))
  let e := g.firstSeam r q
  refine (Equiv.sum_comp d (fun p => conj (future signs (Nat.zero_le q) (e x) p) *
    future signs (Nat.zero_le q) (e y) p)).trans ?_
  rw [future_initial signs left right,e.injective.eq_iff]

include left right in
theorem finish_orthogonal : Wave.Orthonormal (finishWave (g := g) (r := r) (q := q)) :=
  finishWave_orthogonal left right

theorem groupInput_eq (u : g.Cut (initial r q) (cells r q) → ℂ) :
    groupInput signs left u = synth (inputWave signs left) u := rfl

include right in
theorem groupInput_isometry (u v : g.Cut (initial r q) (cells r q) → ℂ) :
    (∑ p, conj (groupInput signs left u p) * groupInput signs left v p) =
      ∑ x, conj (u x) * v x :=
  wave_parseval _ (inputWave_orthogonal signs left right) u v

include left right in
theorem fourier_synth (u : g.Cut (initial r q) (cells r q) → ℂ) :
    Young.fourier (g.rank q) (synth (inputWave signs left) u) =
      synth finishWave (rectangle signs u) :=
  funext (fourier_rectangle signs left right u)

include left right in
theorem extract_rectangle (u : g.Cut (initial r q) (cells r q) → ℂ) :
    read finishWave (Young.fourier (g.rank q) (groupInput signs left u)) = rectangle signs u := by
  rw [groupInput_eq,fourier_synth signs left right]
  exact (finish_orthogonal left right).extract _

include left right in
theorem inverse_synth (v : g.Cut (finalPath r q) [] → ℂ) :
    (Young.fourier (g.rank q)).symm (synth finishWave v) =
      groupInput signs left ((rectangle signs).symm v) := by
  apply (Young.fourier _).injective
  rw [LinearEquiv.apply_symm_apply,groupInput_eq,fourier_synth signs left right,
    LinearEquiv.apply_symm_apply]

include left right in
theorem extract_inverse (v : g.Cut (finalPath r q) [] → ℂ) :
    read (inputWave signs left) ((Young.fourier (g.rank q)).symm (synth finishWave v)) =
      (rectangle signs).symm v := by
  rw [inverse_synth signs left right,groupInput_eq,(inputWave_orthogonal signs left right).extract]


include left right in
/-- Reading arbitrary ambient Fourier coefficients and applying the
inverse rectangle is the adjoint of synthesis followed by the QFT. -/
theorem read_inverse (z : Label (g.rank q) → ℂ) :
    read (inputWave signs left) ((Young.fourier (g.rank q)).symm z) =
      (rectangle signs).symm (read finishWave z) := by
  funext x
  let u : g.Cut (initial r q) (cells r q) → ℂ := Pi.single x 1
  let f := (Young.fourier (g.rank q)).symm z
  have h : (∑ t, conj (u t) * read (inputWave signs left) f t) =
      ∑ t, conj (u t) * (rectangle signs).symm (read finishWave z) t := by
    rw [← Wave.adjoint,← Young.parseval,fourier_synth signs left right,
      show Young.fourier _ f = z from LinearEquiv.apply_symm_apply _ _,
      Wave.adjoint,rectangle_adjoint]
  simpa [u,Pi.single_apply,f] using h

include left right in
theorem read_fourier (f : GroupN (g.rank q) → ℂ) :
    read finishWave (Young.fourier (g.rank q) f) =
      rectangle signs (read (inputWave signs left) f) := by
  apply (rectangle signs).symm.injective
  rw [LinearEquiv.symm_apply_apply,← read_inverse signs left right,
    LinearEquiv.symm_apply_apply]

include left right in
theorem fourier_project (f : GroupN (g.rank q) → ℂ) :
    Young.fourier (g.rank q) (project (inputWave signs left) f) =
      project (finishWave (r := r)) (Young.fourier (g.rank q) f) := by
  rw [Wave.project,Wave.project,LinearMap.comp_apply,LinearMap.comp_apply,
    fourier_synth signs left right,read_fourier signs left right]

include left right in
theorem inverse_project (z : Label (g.rank q) → ℂ) :
    (Young.fourier (g.rank q)).symm (project (finishWave (r := r)) z) =
      project (inputWave signs left) ((Young.fourier (g.rank q)).symm z) := by
  apply (Young.fourier _).injective
  rw [LinearEquiv.apply_symm_apply,fourier_project signs left right,LinearEquiv.apply_symm_apply]

include left right in
/-- The whole orthogonal complement stays outside the selected sector. -/
theorem sector_complement (f : GroupN (g.rank q) → ℂ) :
    read (inputWave signs left) f = 0 ↔
      read (finishWave (r := r)) (Young.fourier (g.rank q) f) = 0 := by
  rw [read_fourier signs left right]
  exact ((rectangle signs).map_eq_zero_iff).symm


/-- One normalized permutation-space input per binary matching table. -/
def tableWave (T : g.Table r q) : GroupN (g.rank q) → ℂ :=
  inputWave signs left ((tableEquiv left right r q).symm T)

/-- One canonical Fourier-space output per pair of signed strip chains. -/
def chainWave (B : g.Both r q) : Label (g.rank q) → ℂ :=
  finishWave ((chainsEquiv g r q).symm B)

theorem tableWave_orthogonal : Wave.Orthonormal (tableWave signs left right) := by
  intro T U
  unfold tableWave
  rw [inputWave_orthogonal signs left right _ _]
  exact if_congr (tableEquiv left right r q).symm.injective.eq_iff rfl rfl

include left right in
theorem chainWave_orthogonal : Wave.Orthonormal (chainWave (g := g) (r := r) (q := q)) := by
  intro B C
  unfold chainWave
  rw [finishWave_orthogonal left right,(chainsEquiv g r q).symm.injective.eq_iff]

theorem closed_synthesis (u : g.Table r q → ℂ) :
    Young.fourier (g.rank q) (synth (tableWave signs left right) u) =
      synth chainWave (closedRectangle signs left right u) := by
  let e := tableEquiv left right r q
  let v := u ∘ e
  have he : synth (tableWave signs left right) u = groupInput signs left v := by
    funext p
    have h := Equiv.sum_comp e (fun T => u T * tableWave signs left right T p)
    simp only [tableWave,show tableEquiv left right r q = e from rfl,Equiv.symm_apply_apply] at h
    exact h.symm
  rw [he,groupInput_eq,fourier_synth signs left right]
  funext l
  exact (Equiv.sum_comp (chainsEquiv g r q).symm
    (fun y => rectangle signs v y * finishWave y l)).symm

theorem closed_extraction (u : g.Table r q → ℂ) :
    read chainWave (Young.fourier (g.rank q) (synth (tableWave signs left right) u)) =
      closedRectangle signs left right u := by
  rw [closed_synthesis,(chainWave_orthogonal left right).extract]

theorem closed_inverse_extraction (v : g.Both r q → ℂ) :
    read (tableWave signs left right) ((Young.fourier (g.rank q)).symm (synth chainWave v)) =
      (closedRectangle signs left right).symm v := by
  obtain ⟨u,rfl⟩ := (closedRectangle signs left right).surjective v
  rw [← closed_synthesis,LinearEquiv.symm_apply_apply,
    (tableWave_orthogonal signs left right).extract,LinearEquiv.symm_apply_apply]



/-- Even for arbitrary Fourier data, the extracted chain coordinates
depend only on the table component of the input. -/
theorem closed_read_fourier (f : GroupN (g.rank q) → ℂ) :
    read chainWave (Young.fourier (g.rank q) f) =
      closedRectangle signs left right (read (tableWave signs left right) f) := by
  have h : (read (tableWave signs left right) f) ∘ (tableEquiv left right r q) =
      read (inputWave signs left) f := by
    funext x
    change (∑ p, conj (tableWave signs left right (tableEquiv left right r q x) p) * f p) = _
    simp only [tableWave,Equiv.symm_apply_apply]
    rfl
  funext b
  have e := congrFun (read_fourier signs left right f) ((chainsEquiv g r q).symm b)
  rw [← h] at e
  exact e

theorem closed_read_inverse (z : Label (g.rank q) → ℂ) :
    read (tableWave signs left right) ((Young.fourier (g.rank q)).symm z) =
      (closedRectangle signs left right).symm (read chainWave z) := by
  apply (closedRectangle signs left right).injective
  rw [LinearEquiv.apply_symm_apply,← closed_read_fourier,LinearEquiv.apply_symm_apply]

theorem closed_project (f : GroupN (g.rank q) → ℂ) :
    Young.fourier (g.rank q) (project (tableWave signs left right) f) =
      project (chainWave (r := r)) (Young.fourier (g.rank q) f) := by
  rw [project,project,LinearMap.comp_apply,LinearMap.comp_apply,closed_synthesis,
    closed_read_fourier signs left right]

theorem closed_entry (T : g.Table r q) (B : g.Both r q) :
    closedRectangle signs left right (Pi.single T 1) B =
      ∑ l, conj (chainWave B l) * Young.fourier (g.rank q) (tableWave signs left right T) l := by
  have e := congrFun (closed_extraction signs left right (Pi.single T 1)) B
  rw [Wave.synth_one] at e
  exact e.symm

end Fourier.RectangleSchedule.Geometry
