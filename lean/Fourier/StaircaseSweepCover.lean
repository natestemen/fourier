import Fourier.StaircaseSweepOutside

/-!
# Exact decomposition into exterior views

These are permutations of basis labels. No weight for the number of
interior paths appears in the Euclidean norm.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid Strip

variable {n : ℕ} (W : Tile n) (s : Orientation)

abbrev Before := (grid s).Cut W.entry (W.cells ++ W.rest)
abbrev Segment := Surround.Control W.place s
abbrev view {s : Orientation} (c : W.Segment s) := Surround.choose W.place c

def after : (Σ c : W.Segment s, W.Output (W.view c)) ≃ W.LabelAt s :=
  (Equiv.ofBijective (Surround.insert W.place W.placed (Slice.Place.end_ready _ _))
    ⟨Surround.injective _ _ _,Surround.covers _ _⟩).trans
      (reindexCut s W.end_frame (rfl : W.rest = W.rest))

def beforeMap : (Σ c : W.Segment s, W.Input (W.view c)) → W.Before s :=
  reindexCut s W.start_frame (congrArg (· ++ W.rest) W.shift_cells) ∘
    Surround.insert W.place W.placed (ready_initial _ _)

theorem after_at (v : W.Target s) (c : W.Segment s) (y : W.Output (W.view c)) :
    v (W.after s ⟨c,y⟩) = W.outgoing (W.view c) v y := rfl

theorem before_at (v : W.Source s) (c : W.Segment s) (x : W.Input (W.view c)) :
    v (W.beforeMap s ⟨c,x⟩) = W.incoming (W.view c) v x := rfl

theorem cover : Function.Surjective (W.beforeMap s) := by
  intro x
  by_contra h
  let v : W.Source s := Pi.single x 1
  have vanish (c : W.Segment s) : W.incoming (W.view c) v = 0 := by
    funext i
    rw [← W.before_at]
    exact Pi.single_eq_of_ne (fun eq => h ⟨⟨c,i⟩,eq⟩) _
  have zero : W.ordinary s v = 0 := by
    funext j
    obtain ⟨⟨c,y⟩,rfl⟩ := (W.after s).surjective j
    rw [W.after_at s (W.ordinary s v) c y,W.restricted,vanish,map_zero]
    rfl
  have vzero := (W.ordinary s).injective (zero.trans (map_zero (W.ordinary s)).symm)
  have hz : (1:ℂ) = 0 := by simpa [v] using congrFun vzero x
  exact one_ne_zero hz

def before : (Σ c : W.Segment s, W.Input (W.view c)) ≃ W.Before s :=
  Equiv.ofBijective (W.beforeMap s)
    ⟨(reindexCut s W.start_frame (congrArg (· ++ W.rest) W.shift_cells)).injective.comp
      (Surround.injective _ _ _),W.cover s⟩

theorem before_mass (v : W.Source s) :
    (∑ c : W.Segment s, amplitudeNorm (W.incoming (W.view c) v)^2) = amplitudeNorm v^2 := by
  unfold amplitudeNorm
  rw [Real.sq_sqrt (by positivity),← Equiv.sum_comp (W.before s) (fun i => ‖v i‖^2),
    Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [Real.sq_sqrt (by positivity)]
  rfl

end Fourier.Staircase.Sweep.Tile
