import Fourier.StaircaseSweepBandPlan
import Fourier.StaircaseSweepFourier

/-!
# Fourier transform with one encoder per band rectangle

The two regions use the same physical band intervals. Each region
chooses its own signed partition within those intervals. Both use
the actual user-independent permutation code at the initial cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Contents Young Strip Cut.Axes Carrier.Circuit

variable {n b : ℕ}

namespace Layout
variable (D : Layout n b) (s : Orientation)

def firstBands : (GroupN n → ℂ) →ₗ[ℂ] (D.branch.State s → ℂ) :=
  (D.front.bands D.label s .horizontal).comp
    ((Cut.input D.branch.image D.branch.domain).trans (renameSpace (native s n).symm)).toLinearMap

def lastBands : (D.branch.State s → ℂ) →ₗ[ℂ] (Label n → ℂ) :=
  (Cut.output D.branch.image⁻¹ D.branch.domain⁻¹).toLinearMap.comp
    ((Cut.Branch.read s).comp (D.back.bands D.label s .vertical))

theorem firstBands_eq (z : GroupN n → ℂ) (ok : Signed D.file Cut.Axes.before (orig n b) z) :
    D.firstBands s z = D.branch.left s z := by
  have h := D.prepared .horizontal (v := z) (by rwa [horizontal_first])
  have init (v : GroupN n → ℂ) : anyCut s (.start n) v = v ∘ native s n := by
    change anyCut s (.of_ready (ready_initial n n)) v = _
    rw [anyCut_public s (ready_initial n n),cutMap_initial]
  have eq := D.front.bands_eq (s := s) D.label (.start n) D.branch.reached h
  rw [init] at eq
  exact eq

theorem lastBands_eq (z : D.branch.State s → ℂ)
    (ok : Signed D.file Cut.Axes.after (atFile s D.file) z) :
    D.lastBands s z = D.branch.right s z := by
  obtain ⟨u,rfl⟩ := (anyCut s D.branch.reached).surjective z
  have h := D.signed .vertical (s := s) (v := u) (by rwa [vertical_last])
  have eq := D.back.bands_eq (s := s) D.label D.branch.reached
    (D.branch.reached.after D.branch.tail (es := []) (by rw [List.append_nil])) h
  simp only [lastBands,Cut.Branch.right,LinearMap.comp_apply,eq,LinearEquiv.coe_coe]
  rw [Cut.Branch.rest,transfer_apply]

end Layout

def bandRegions (big : M ≤ b) (fit : n ≤ b) (s : Orientation) : Regions n b s where
  left m := if h : Complete m then (Layout.mk big fit m h).firstBands s else 0
  right m := if h : Complete m then (Layout.mk big fit m h).lastBands s else 0
  first := by
    intro m z ok
    split
    · next h => exact (Layout.mk big fit m h).firstBands_eq s z ok
    · next h => rw [zero_of_incomplete h ok,map_zero,map_zero]
  last := by
    intro m z ok
    split
    · next h => exact (Layout.mk big fit m h).lastBands_eq s z ok
    · next h => rw [zero_of_incomplete h ok,map_zero,map_zero]

theorem band_fourier (big : M ≤ b) (fit : n ≤ b) (s : Orientation) (v : GroupN n → ℂ) :
    (bandRegions big fit s).execute v = put (Contents.Reading.Bank.blank _) (fourier n v) :=
  Regions.correct _ _

end Fourier.Staircase.Sweep
