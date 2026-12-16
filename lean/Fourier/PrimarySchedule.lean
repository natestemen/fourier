import Fourier.SecondaryAudit
import Fourier.ReadingEncounter

/-!
# The public primary panel sweep

Unlike the secondary schedule this sweep never regroups the bands.
It exchanges the two lists in their original chunk-major order.
The orientation test is on unslabbed dyadic indices, with ties broken
by the original panel. The threshold is the rounded public scale.
-/

noncomputable section
namespace Fourier.Primary
open Secondary Contents Contents.Reading.Bank Strip Layout

local instance : DecidableEq Orientation := by
  intro x y
  cases x <;> cases y <;> first | exact isTrue rfl | exact isFalse (by intro h;cases h)

def source (b : ℕ) := slots false (t b) (chunks b)
def target (b : ℕ) := slots true (t b) (chunks b)

def moves (b : ℕ) := cross (source b) (target b)

abbrev Task (b : ℕ) := {m : Move // m ∈ moves b}

def tasks (b : ℕ) : List (Task b) := (moves b).attach

theorem task_length (b : ℕ) : (tasks b).length = (chunks b * t b)^2 := by
  rw [tasks,List.length_attach,moves,cross_count]
  simp [source,target,pow_two]

theorem task_trace (b : ℕ) :
    Trace (initial false (t b) (chunks b)) ((tasks b).map Subtype.val)
      (initial true (t b) (chunks b)) := by
  rw [tasks,List.attach_map_subtype_val]
  exact cross_trace (source b) (target b)

def choose (v z i k : ℕ) : Orientation × Orientation :=
  if z ≤ Reading.V v (max i k) then (.horizontal,.horizontal)
  else if z ≤ Reading.H (min i k) then (.vertical,.vertical)
  else if i ≤ k then (.horizontal,.vertical) else (.vertical,.horizontal)

def cap (v i : ℕ) (d : Orientation) :=
  match d with
  | .horizontal => Reading.H i
  | .vertical => Reading.V v i

theorem choice_bound (v z i k : ℕ) :
    let d := choose v z i k
    let x := cap v i d.1
    let y := cap v k d.2
    if d.1 = d.2 then x*z ≤ v ∧ y*z ≤ v else x ≤ z ∧ y ≤ z := by
  dsimp only [choose]
  split
  next h =>
    simp only [cap,if_pos]
    exact ⟨(Nat.mul_le_mul_left _ h).trans (Reading.intersections v (le_max_left _ _)),
      (Nat.mul_le_mul_left _ h).trans (Reading.intersections v (le_max_right _ _))⟩
  next h =>
    split
    next g =>
      simp only [cap,if_pos]
      rw [Nat.mul_comm _ z,Nat.mul_comm _ z]
      exact ⟨(Nat.mul_le_mul_right _ g).trans (Reading.intersections v (min_le_left _ _)),
        (Nat.mul_le_mul_right _ g).trans (Reading.intersections v (min_le_right _ _))⟩
    next g =>
      split
      next le =>
        rw [max_eq_right le] at h
        rw [min_eq_left le] at g
        exact ⟨le_of_not_ge g,le_of_not_ge h⟩
      next gt =>
        rw [max_eq_left (le_of_not_ge gt)] at h
        rw [min_eq_right (le_of_not_ge gt)] at g
        exact ⟨le_of_not_ge h,le_of_not_ge g⟩

abbrev Key (b : ℕ) := Chunks.Key (chunks b)

namespace Task
variable {b : ℕ} (m : Task b)

theorem first : m.val.x.side = false ∧ m.val.x.chunk < chunks b ∧ m.val.x.band < t b := by
  obtain ⟨d,c,i⟩ := rows_slots (cross_mem m.property).1
  exact ⟨d,List.mem_range.mp c,List.mem_range.mp i⟩

theorem second : m.val.y.side = true ∧ m.val.y.chunk < chunks b ∧ m.val.y.band < t b := by
  obtain ⟨d,c,i⟩ := rows_slots (cross_mem m.property).2
  exact ⟨d,List.mem_range.mp c,List.mem_range.mp i⟩

def signs (z : ℕ) := choose (w b) z m.val.x.band m.val.y.band

def meeting (z : ℕ) : Meeting (Key b) b where
  left := ⟨(false,⟨m.val.x.chunk,m.first.2.1⟩),⟨m.val.x.band,m.first.2.2⟩,(m.signs z).1⟩
  right := ⟨(true,⟨m.val.y.chunk,m.second.2.1⟩),⟨m.val.y.band,m.second.2.2⟩,(m.signs z).2⟩
  distinct := by simp

theorem first_tag (z : ℕ) :
    Chunks.tag (m.meeting z).left.id (m.meeting z).left.band = m.val.x := by
  exact congrArg (fun d => Slot.mk d m.val.x.chunk m.val.x.band) m.first.1.symm

theorem second_tag (z : ℕ) :
    Chunks.tag (m.meeting z).right.id (m.meeting z).right.band = m.val.y :=
  congrArg (fun d => Slot.mk d m.val.y.chunk m.val.y.band) m.second.1.symm

def same (z : ℕ) : Bool := decide ((m.signs z).1 = (m.signs z).2)

end Task
end Fourier.Primary
