import Fourier.SecondaryDyadic

/-!
# Resolving secondary exchanges into mixed signed runs

A crossing inherits its two orientations from one public stage.
The ideal number of row/column pairs is bounded by the secondary
chunk capacity. The actual lengths of the runs are computed from
the saved chunk shapes, retaining all the empty run slots.
-/

noncomputable section
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents Strip

structure Crossing where
  vertical : Slot → Bool
  move : Move

def Crossing.Mixed (c : Crossing) :=
  (c.vertical c.move.x = false ∧ c.vertical c.move.y = true ∧ Earlier c.move.x c.move.y) ∨
  (c.vertical c.move.y = false ∧ c.vertical c.move.x = true ∧ Earlier c.move.y c.move.x)

def crossings (ss : List Stage) : List Crossing :=
  ss.flatMap fun s => s.moves.map (Crossing.mk s.vertical)

theorem forget (ss : List Stage) : (crossings ss).map Crossing.move = moves ss := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp only [crossings,List.flatMap_cons,List.map_append,List.map_map,moves] at ih ⊢
    rw [ih]
    simp [Function.comp_def]

theorem all_mixed {s j : ℕ} {c : Crossing} (h : c ∈ crossings (schedule s j)) :
    c.Mixed := by
  obtain ⟨a,ha,hc⟩ := List.mem_flatMap.mp h
  obtain ⟨m,hm,rfl⟩ := List.mem_map.mp hc
  exact (sweep s j).mixed a ha _ hm

namespace Crossing
variable {N v j : ℕ} {P : Plan N} (A : Shapes P v j) (c : Crossing)

def owner (d : Bool) := if d then c.move.y else c.move.x

def sign (d : Bool) : Orientation :=
  if c.vertical (c.owner d) then .vertical else .horizontal

def count (v : ℕ) (d : Bool) :=
  if c.vertical (c.owner d) then Reading.V v (c.owner d).band else Reading.H (c.owner d).band

def runs (v : ℕ) (d : Bool) := row d 0 (List.range (c.count v d))

def length (a : Slot) : ℕ :=
  let z := c.owner a.side
  if h : z.chunk < j then Reading.length (c.sign a.side)
    (Reading.block (A z.side ⟨z.chunk,h⟩) z.band) a.band else 0

theorem length_bound (a : Slot) : c.length A a ≤ v / (a.band+1) := by
  unfold length
  dsimp only
  split
  next h =>
    let x := c.owner a.side
    have e := Reading.length_bound (c.sign a.side)
      (Reading.block (A x.side ⟨x.chunk,h⟩) x.band) a.band
    rw [Nat.le_div_iff_mul_le (by omega),Nat.mul_comm]
    exact e.trans ((Reading.slice_le _ _ _ _).trans
      ((A x.side ⟨x.chunk,h⟩).property.trans_le (min_le_left _ _)))
  · exact Nat.zero_le _

theorem offset (d : Bool) (m : ℕ) :
    width (c.length A) (row d 0 (List.range m)) =
      if h : (c.owner d).chunk < j then
        Reading.offset (c.sign d)
          (Reading.block (A (c.owner d).side ⟨(c.owner d).chunk,h⟩) (c.owner d).band) m
      else 0 := by
  induction m with
  | zero => simp [row,Reading.offset]
  | succ m ih =>
    rw [List.range_succ,show row d 0 (List.range m ++ [m]) =
      row d 0 (List.range m) ++ [⟨d,0,m⟩] by simp [row],
      width_append,ih,width_cons,width_nil,Nat.add_zero,length]
    dsimp only
    split
    · rw [Reading.offset_next]
    · rfl

theorem run_width (d : Bool) : width (c.length A) (c.runs v d) = volume A (c.owner d) := by
  rw [runs,offset,volume]
  split
  next h =>
    apply congrArg Finset.card
    apply Finset.filter_true_of_mem
    intro a ha
    have e := Reading.inside_block (A (c.owner d).side ⟨(c.owner d).chunk,h⟩)
      (w := v) (min_le_left _ _) ha
    unfold sign count
    split
    · exact e.2
    · exact e.1
  · rfl

theorem cap (h : c.Mixed) (v : ℕ) : c.count v false * c.count v true ≤ v := by
  rcases h with ⟨hx,hy,lt⟩|⟨hy,hx,lt⟩
  · have le : c.move.x.band ≤ c.move.y.band := lt.elim le_of_lt (fun e => le_of_eq e.1)
    simpa [count,owner,hx,hy] using Reading.intersections v le
  · have le : c.move.y.band ≤ c.move.x.band := lt.elim le_of_lt (fun e => le_of_eq e.1)
    simpa [count,owner,hx,hy,Nat.mul_comm] using Reading.intersections v le

theorem opposite (h : c.Mixed) : c.sign false ≠ c.sign true := by
  rcases h with ⟨hx,hy,_⟩|⟨hy,hx,_⟩ <;> simp [sign,owner,hx,hy]

end Crossing
end Fourier.Secondary
