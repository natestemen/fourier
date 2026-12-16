import Fourier.SecondaryGroups

/-!
# The complete secondary exchange and its public child schedule

Save the two padded lists independently. Collect both panels,
interchange the groups, undo the collections at the new locations,
then restore row orientation and the saved chunk indices. Every
stage reserves an index change for every public band slot, including
idle ones. No recursive call occurs between two moves of a stage.
-/

namespace Fourier.Secondary
open FrameOrder

def slots (d : Bool) (s j : ℕ) := rows d (List.range j) (List.range s)
def packed (d : Bool) (s j : ℕ) := groups d (List.range j) (List.range s)
def initial (d : Bool) (s j : ℕ) := slots d s j ++ slots (!d) s j
def sorted (d : Bool) (s j : ℕ) := packed d s j ++ packed (!d) s j

def gather (d : Bool) (s j : ℕ) :=
  collect d (List.range j) (List.range s) ++
  shift (packed d s j) (collect (!d) (List.range j) (List.range s))

def reset : Stage := ⟨fun _ => false,[]⟩

def schedule (s j : ℕ) :=
  gather false s j ++ interchange (List.range j) (List.range s) (List.range s) ++
  adj (gather true s j) ++ [reset]

variable (d : Bool) (s j : ℕ)

@[simp] theorem slots_length : (slots d s j).length = j*s := by simp [slots]
@[simp] theorem initial_length : (initial d s j).length = 2*j*s := by
  simp only [initial,List.length_append,slots_length];ring

theorem gather_sweep : Sweep (initial d s j) (gather d s j) (sorted d s j) := by
  have h (a : Bool) : Sweep (slots a s j) (collect a (List.range j) (List.range s))
      (packed a s j) := collect_sweep _ _ _ List.pairwise_lt_range
  exact ((h d).after (slots (!d) s j)).append ((h (!d)).before (packed d s j))

theorem sweep : Sweep (initial false s j) (schedule s j) (initial true s j) := by
  have t : Sweep (sorted false s j)
      (interchange (List.range j) (List.range s) (List.range s)) (sorted true s j) :=
    interchange_sweep _ _ _
  have last : Sweep (initial true s j) [reset] (initial true s j) :=
    Sweep.single _ (.nil _) (by simp [Stage.Mixed,reset])
  exact (((gather_sweep false s j).append t).append (gather_sweep true s j).back).append last

theorem gather_length : (gather d s j).length = 2*s := by simp [gather,two_mul]

theorem stage_count : (schedule s j).length = s^2 + 4*s + 1 := by
  simp only [schedule,List.length_append,gather_length,interchange_length,List.length_range,
    length_adj,List.length_cons,List.length_nil]
  ring

theorem gather_count : (moves (gather d s j)).length = 2*pairs j*pairs s := by
  simp only [gather,moves_append,moves_shift,List.length_append,List.length_map,
    collect_count,List.length_range]
  ring

theorem move_count :
    (moves (schedule s j)).length = 4*pairs j*pairs s + s^2*j^2 := by
  simp only [schedule,moves_append,moves_adj,moves_single,reset,List.length_append,
    List.length_reverse,List.length_map,List.length_nil,interchange_count,
    List.length_range,gather_count]
  ring

theorem move_bound : (moves (schedule s j)).length ≤ 2*j^2*s^2 := by
  have b (n : ℕ) : 2*pairs n ≤ n^2 := by
    rw [pairs_twice,pow_two]
    exact Nat.mul_le_mul_left _ (Nat.sub_le _ _)
  rw [move_count,show 4*pairs j*pairs s = (2*pairs j)*(2*pairs s) by ring]
  calc
    _ ≤ j^2*s^2 + s^2*j^2 := Nat.add_le_add (Nat.mul_le_mul (b j) (b s)) le_rfl
    _ = _ := by ring

def stageCalls (v : ℕ) (bands : List Slot) (_ : Stage) := changes v bands.length

def calls (v s j : ℕ) :=
  changes v (2*j) ++ (schedule s j).flatMap (stageCalls v (initial false s j)) ++
  changes v (2*j)

private theorem constant {α β : Type} (l : List α) (r : List β) :
    l.flatMap (fun _ => r) = (List.range l.length).flatMap (fun _ => r) := by
  simp only [List.flatMap_def,List.map_const',List.length_range]

theorem calls_exact (v : ℕ) : calls v s j = FrameOrder.secondary v s j := by
  unfold calls stageCalls
  rw [constant (schedule s j),stage_count,initial_length]
  rfl

theorem encounter_exact (v : ℕ) :
    changes v (2*(2*j+1)) ++ calls v s j ++ changes v (2*(2*j+1)) =
      FrameOrder.encounter v s j true := by
  rw [calls_exact]
  rfl

end Fourier.Secondary
