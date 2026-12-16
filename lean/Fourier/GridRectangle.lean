import Fourier.GridRanges
import Fourier.SingletonWeave

/-!
# An explicit geometric route through each band rectangle

Cross the columns of a slice in increasing order, each through all
the rows of the other slice. The starting and ending frontiers exhibit
the two contiguous bands and all exterior positions. Empty slices
have the empty route.
-/

namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Edge
variable {n l r u v : ℕ} {α : Type}

def stripe (l r : ℕ) (j : ℕ) : List Cell :=
  (List.range' l (r-l)).map fun i => (i,j)

def square (l r u v : ℕ) : List Cell :=
  (List.range' u (v-u)).flatMap (stripe l r)

theorem stripe_route (p q : Frontier) (hr : r ≤ n) (hl : l ≤ r)
    (len : p.length = n-r+u) :
    Route n (p ++ rowList l r ++ col u :: q) (stripe l r u)
      (p ++ col u :: (rowList l r ++ q)) := by
  induction r,hl using Nat.le_induction generalizing p with
  | base =>
    simp [stripe,rowList]
    exact .nil _
  | succ i hi ih =>
    have h := ih (p ++ [row i]) (by omega) (by simp;omega)
    have t : Adjacent n (i,u) (p ++ row i :: col u :: (rowList l i ++ q))
        (p ++ col u :: row i :: (rowList l i ++ q)) :=
      ⟨p,_,by unfold vertex;omega,rfl,rfl⟩
    have eq : stripe l (i+1) u = stripe l i u ++ [(i,u)] := by
      simp [stripe,show i+1-l = i-l+1 by omega,List.range'_1_concat,Nat.add_sub_of_le hi]
    rw [rowList_step hi,eq]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h ⊢
    exact h.append (.cons t (.nil _))

theorem square_route (p q : Frontier) (hr : r ≤ n) (hl : l ≤ r) (hu : u ≤ v)
    (len : p.length = n-r+u) :
    Route n (p ++ rowList l r ++ colList u v ++ q) (square l r u v)
      (p ++ colList u v ++ rowList l r ++ q) := by
  induction hu using Nat.decreasingInduction generalizing p with
  | self =>
    simp [square,colList]
    exact .nil _
  | of_succ i hi ih =>
    have h := stripe_route (u := i) p (colList (i+1) v ++ q) hr hl len
    have f := ih (p ++ [col i]) (by simp;omega)
    have eq : square l r i v = stripe l r i ++ square l r (i+1) v := by
      rw [square,show v-i = v-(i+1)+1 by omega,List.range'_succ,List.flatMap_cons]
      rfl
    rw [colList_step hi,eq]
    simp only [List.cons_append,List.append_assoc,List.nil_append] at h f ⊢
    exact h.append f

theorem colList_join {i : ℕ} (h : u ≤ i) (l : i ≤ v) :
    colList u i ++ colList i v = colList u v := by
  have he := List.range'_append_1 (s := u) (m := i-u) (n := v-i)
  rw [show u+(i-u) = i by omega,show i-u+(v-i) = v-u by omega] at he
  simp only [colList,← he,List.map_append]

def cut (n u v i : ℕ) : Frontier :=
  colList 0 u ++ rowList i n ++ colList u v ++ rowList 0 i ++ colList v n

def straight (n j : ℕ) : Frontier := colList 0 j ++ rowList 0 n ++ colList j n

theorem cut_zero (hu : u ≤ v) (hv : v ≤ n) : cut n u v 0 = straight n u := by
  have emp : rowList 0 0 = [] := rfl
  simp only [cut,straight,emp,List.append_nil,List.append_assoc,colList_join hu hv]

theorem cut_end (n : ℕ) (hu : u ≤ v) : cut n u v n = straight n v := by
  have emp : rowList n n = [] := by simp [rowList]
  rw [cut,emp,List.append_nil,colList_join (Nat.zero_le _) hu]
  rfl

theorem cut_route (hl : l ≤ r) (hr : r ≤ n) (hu : u ≤ v) :
    Route n (cut n u v l) (square l r u v) (cut n u v r) := by
  have h := square_route (colList 0 u ++ rowList r n)
    (rowList 0 l ++ colList v n) hr hl hu (by simp [colList,rowList];omega)
  rw [List.append_assoc (colList 0 u) (rowList r n) (rowList l r),
    rowList_join hl hr] at h
  rw [List.append_assoc _ (rowList l r) (rowList 0 l ++ _),
    ← List.append_assoc (rowList l r) (rowList 0 l) _,rowList_join (Nat.zero_le _) hl] at h
  simpa only [cut,List.append_assoc] using h

end Fourier.RectangleSchedule.UnitGrid.Chunks
