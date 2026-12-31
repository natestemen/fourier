import Fourier.StaircaseEndOrder

/-!
# A boundary predicate using one adjacent key

A tie class occupies an interval of the traversal. Its first or last
element is the appropriate extremum after the orientation is applied.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip Young Young.StripSeed Finset LocalRows

variable {k : ℕ} {s : Orientation} {A B : YoungDiagram} {i j : Fin k}

def prev (s : Orientation) (high : Bool) :=
  if s = .vertical then !high else high

def near (left : Bool) (i j : Fin k) :=
  if left then j.val+1 = i.val else i.val+1 = j.val

def earlier (left : Bool) (i j : Fin k) :=
  if left then j < i else i < j

def prefer (high : Bool) (x y : ℕ) :=
  if high then y < x else x < y

def mark (V : Fin k → Cell) (left : Bool) (i : Fin k) :=
  active V i ∧ ∀ j, near left i j → (V j).1 ≠ (V i).1

theorem near_unique {left : Bool} {l : Fin k} (a : near left i j) (b : near left i l) : j = l := by
  cases left <;> simp only [near,if_true,if_false,Bool.false_eq_true] at * <;> omega

abbrev array (s : Orientation) (A B : YoungDiagram) := @data k s (B.cells \ A.cells)
abbrev cells (s : Orientation) (A B : YoungDiagram) := changed s (B.cells \ A.cells)

variable (v : Valid s A B)

theorem same {V : Fin k → Cell} (hi : active V i) (hj : active V j) :
    (point V i).1 = (point V j).1 ↔ (V i).1 = (V j).1 := by
  unfold active at *
  simp only [point]
  omega

local notation "V" => array (k := k) s A B
include v in
theorem ascending (hi : active V i) (hj : active V j) (lt : i ≤ j) : (V i).1 ≤ (V j).1 := by
  rcases lt.eq_or_lt with rfl|lt
  · exact le_rfl
  have e := order v lt hi hj
  change (_ < _ ∨ _ = _ ∧ _) at e
  simp only [point] at e
  unfold active at hi hj
  unfold array at *
  omega

include v in
theorem interval {l : Fin k} (hi : active V i) (hj : active V j) (eq : (V j).1 = (V i).1)
    (a : i ≤ l) (b : l ≤ j) : (V l).1 = (V i).1 := by
  have hl := between hi hj a b
  exact le_antisymm ((ascending v hl hj b).trans_eq eq) (ascending v hi hl a)

include v in
theorem boundary (left : Bool) (hi : active V i) :
    mark V left i ↔ ∀ j, earlier left i j → (V j).1 ≠ (V i).1 := by
  constructor
  · intro h j lt eq
    have hj : active V j := by unfold active; rw [eq]; exact hi
    cases left
    · change i < j at lt
      let l : Fin k := ⟨i.val+1,by omega⟩
      exact h.2 l rfl (interval v hi hj eq (show i ≤ l by simp only [Fin.le_def,l];omega) (by simp only [Fin.le_def,l];omega))
    · change j < i at lt
      let l : Fin k := ⟨i.val-1,by omega⟩
      have e := interval v hj hi eq.symm (show j ≤ l by simp only [Fin.le_def,l];omega) (by simp only [Fin.le_def,l];omega)
      exact h.2 l (show l.val+1 = i.val by change i.val-1+1 = i.val;omega) (e.trans eq)
  · intro h
    refine ⟨hi,fun j e => h j ?_⟩
    cases left <;> simp only [near,earlier,if_true,if_false,Bool.false_eq_true] at * <;> omega

def extreme (F : Finset Cell) (high : Bool) (x : Cell) :=
  ∀ y ∈ F, y.1 = x.1 → ¬ prefer high x.2 y.2

include v in
theorem direction (high : Bool) (hi : active V i) (hj : active V j)
    (eq : (point V j).1 = (point V i).1) :
    earlier (prev s high) i j ↔ prefer high (point V i).2 (point V j).2 := by
  rcases lt_trichotomy i j with lt|rfl|lt
  · have e := (order v lt hi hj).resolve_left (not_lt.mpr eq.le)
    cases s <;> cases high <;> simp only [array,prev,earlier,prefer,if_true,if_false,
      Bool.false_eq_true,reduceCtorEq,Bool.not_true,Bool.not_false] at * <;> omega
  · cases high <;> simp [earlier,prefer]
  · have e := (order v lt hj hi).resolve_left (not_lt.mpr eq.symm.le)
    cases s <;> cases high <;> simp only [array,prev,earlier,prefer,if_true,if_false,
      Bool.false_eq_true,reduceCtorEq,Bool.not_true,Bool.not_false] at * <;> omega

include v in
theorem criterion (cap : #(B.cells \ A.cells) ≤ k) (high : Bool) (hi : active V i) :
    mark V (prev s high) i ↔ extreme (cells s A B) high (point V i) := by
  rw [boundary v _ hi]
  constructor
  · intro h y mem eq bad
    obtain ⟨j,hj,rfl⟩ := covers cap mem
    exact h j ((direction v high hi hj eq).mpr bad) ((same hj hi).mp eq)
  · intro h j lt eq
    have hj : active V j := by unfold active; rw [eq]; exact hi
    have e := (same hj hi).mpr eq
    exact h _ (contains hj) e ((direction v high hi hj e).mp lt)

end Fourier.Staircase.Profile.EdgeScan
