import Fourier.StaircaseExchangeMerge

/-!
# Collect, exchange and undo both stable collections

Each input list has its own chunks. The left collection appends
successive blocks. The right collection prepends from the far end.
At the output we use the inverse appending collection on the new left
and the inverse prepending collection on the new right.
-/

namespace Fourier.Staircase.Exchange
open Secondary

def groups (d : Bool) (cs : List ℕ) : Side := fun b => rows d cs b.bands
def keys (bs : List Bin) := bs.flatMap Bin.bands

theorem groups_append (d : Bool) (cs ds : List ℕ) :
    groups d (cs ++ ds) = pair (groups d cs) (groups d ds) := by
  funext b; exact List.flatMap_append

theorem single (d : Bool) (c : ℕ) (bs : List Bin) :
    atKeys (groups d [c]) bs = row d c (keys bs) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    change (row d c b.bands ++ []) ++ atKeys (groups d [c]) bs = _
    rw [List.append_nil,ih]
    simp only [keys,row,List.flatMap_cons,List.map_append]

def prepend (d : Bool) (bs : List Bin) : List ℕ → List Job
  | [] => []
  | c::cs => shift (row d c (keys bs)) (prepend d bs cs) ++
      merge (groups d [c]) (groups d cs) bs

/-- The argument of appendFrom is the reversed list of chunks. -/
def appendFrom (d : Bool) (bs : List Bin) : List ℕ → List Job
  | [] => []
  | c::cs => appendFrom d bs cs ++ merge (groups d cs.reverse) (groups d [c]) bs

variable (d : Bool) (bs : List Bin) (cs : List ℕ)

theorem prepend_route :
    Route (rows d cs (keys bs)) (prepend d bs cs) (atKeys (groups d cs) bs) := by
  induction cs with
  | nil =>
    rw [show atKeys (groups d []) bs = [] by simp [atKeys,groups,rows]]
    exact .nil _
  | cons c cs ih =>
    have h := merge_route (groups d [c]) (groups d cs) bs
    rw [single,← groups_append] at h
    exact (ih.before (row d c (keys bs))).append h

theorem appendFrom_route :
    Route (rows d cs.reverse (keys bs)) (appendFrom d bs cs)
      (atKeys (groups d cs.reverse) bs) := by
  induction cs with
  | nil =>
    rw [show atKeys (groups d [].reverse) bs = [] by simp [atKeys,groups,rows]]
    exact .nil _
  | cons c cs ih =>
    have h := merge_route (groups d cs.reverse) (groups d [c]) bs
    rw [single,← groups_append] at h
    rw [List.reverse_cons,appendFrom,show rows d (cs.reverse ++ [c]) (keys bs) =
      rows d cs.reverse (keys bs) ++ row d c (keys bs) by simp [rows]]
    exact (ih.after (row d c (keys bs))).append h

theorem prepend_pure : exceptions (prepend d bs cs) = [] := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [prepend,exceptions_append,exceptions_shift,ih,merge_pure];rfl

theorem appendFrom_pure : exceptions (appendFrom d bs cs) = [] := by
  induction cs with
  | nil => rfl
  | cons c cs ih => rw [appendFrom,exceptions_append,ih,merge_pure];rfl

def collect :=
  appendFrom d bs cs.reverse ++ shift (atKeys (groups d cs) bs) (prepend (!d) bs cs)

theorem collect_route :
    Route (rows d cs (keys bs) ++ rows (!d) cs (keys bs)) (collect d bs cs)
      (atKeys (groups d cs) bs ++ atKeys (groups (!d) cs) bs) := by
  have h := appendFrom_route d bs cs.reverse
  rw [List.reverse_reverse] at h
  exact (h.after _).append ((prepend_route (!d) bs cs).before _)

theorem collect_pure : exceptions (collect d bs cs) = [] := by
  rw [collect,exceptions_append,appendFrom_pure,exceptions_shift,prepend_pure]; rfl

def sweep (bs : List Bin) (j : ℕ) :=
  let cs := List.range j
  collect false bs cs ++ center (groups false cs) (groups true cs) bs ++ back (collect true bs cs)

variable {bs : List Bin} {s : ℕ} (j : ℕ)

theorem sweep_route (cover : keys bs = List.range s) :
    Route (initial false s j) (sweep bs j) (initial true s j) := by
  have h := collect_route false bs (List.range j)
  have k := collect_route true bs (List.range j)
  rw [cover] at h k
  exact ((h.append (center_route _ _ _))).append k.inverse

theorem sweep_exceptions :
    (exceptions (sweep bs j)).map exception =
      (bs.filter fun b => b.left == b.right).map fun b =>
        (groups false (List.range j) b,groups true (List.range j) b,b.left,b.right) := by
  dsimp only [sweep]
  rw [exceptions_append,exceptions_append,collect_pure,back_pure (collect_pure true bs _),
    List.nil_append,List.append_nil,center_exceptions,ties_exceptions]

end Fourier.Staircase.Exchange
