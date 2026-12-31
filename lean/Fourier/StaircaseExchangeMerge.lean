import Fourier.StaircaseExchangeJobs

/-!
# Stable exchanges of sorted lists

The common key list may have empty groups. The strict merge moves the
new group across precisely the remaining higher groups. Once the two
lists interleave, interchange each tied pair once and undo the strict
merge for the opposite pair of lists. This commutes the disjoint tie
and strict steps of the weak merge.
-/

namespace Fourier.Staircase.Exchange
open Secondary

structure Bin where
  bands : List ℕ
  left : Bool
  right : Bool

abbrev Side := Bin → List Slot
def atKeys (xs : Side) (bs : List Bin) := bs.flatMap xs
def pair (xs ys : Side) : Side := fun b => xs b ++ ys b

/-- A zero-length list of *slots* permits omitting the entire exchange.
A slot of zero physical width remains a slot in this public schedule. -/
def strict (p x y : List Slot) : List Job :=
  if x = [] ∨ y = [] then [] else [⟨p,x,y,true,false⟩]

theorem strict_route (p x y r : List Slot) :
    Route (p ++ x ++ y ++ r) (strict p x y) (p ++ y ++ x ++ r) := by
  rw [strict]
  split
  next h =>
    rcases h with rfl|rfl <;> simp only [List.append_nil] <;> exact .nil _
  · exact .one _ _ _ _ _ _

theorem strict_pure (p x y : List Slot) : exceptions (strict p x y) = [] := by
  unfold strict; split <;> rfl

def merge (xs ys : Side) : List Bin → List Job
  | [] => []
  | b::bs => strict (xs b) (atKeys xs bs) (ys b) ++
      shift (xs b ++ ys b) (merge xs ys bs)

def ties (xs ys : Side) : List Bin → List Job
  | [] => []
  | b::bs => ⟨[],xs b,ys b,b.left,b.right⟩ ::
      shift (ys b ++ xs b) (ties xs ys bs)

def center (xs ys : Side) (bs : List Bin) :=
  merge xs ys bs ++ ties xs ys bs ++ back (merge ys xs bs)

variable (xs ys : Side) (bs : List Bin)

theorem merge_route :
    Route (atKeys xs bs ++ atKeys ys bs) (merge xs ys bs) (atKeys (pair xs ys) bs) := by
  induction bs with
  | nil => exact .nil _
  | cons b bs ih =>
    have h := (strict_route (xs b) (atKeys xs bs) (ys b) (atKeys ys bs))
    have j := ih.before (xs b ++ ys b)
    rw [List.append_assoc (xs b ++ ys b)] at h
    simpa only [atKeys,pair,List.flatMap_cons,List.append_assoc,merge] using h.append j

theorem ties_route :
    Route (atKeys (pair xs ys) bs) (ties xs ys bs) (atKeys (pair ys xs) bs) := by
  induction bs with
  | nil => exact .nil _
  | cons b bs ih =>
    have j := ih.before (ys b ++ xs b)
    have h := Route.one [] (xs b) (ys b) (atKeys (pair xs ys) bs) b.left b.right
    rw [List.nil_append] at h
    simpa only [atKeys,pair,List.flatMap_cons,List.append_assoc,ties,List.singleton_append]
      using h.append j

theorem center_route :
    Route (atKeys xs bs ++ atKeys ys bs) (center xs ys bs) (atKeys ys bs ++ atKeys xs bs) :=
  ((merge_route xs ys bs).append (ties_route xs ys bs)).append (merge_route ys xs bs).inverse

theorem merge_pure : exceptions (merge xs ys bs) = [] := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    rw [merge,exceptions_append,strict_pure,exceptions_shift,ih]; rfl

theorem center_exceptions : exceptions (center xs ys bs) = exceptions (ties xs ys bs) := by
  rw [center,exceptions_append,exceptions_append,merge_pure,back_pure (merge_pure ys xs bs),
    List.nil_append,List.append_nil]

/-- The signs and entire contents of each exceptional pair of bins are
independent of the instantiations of all saved carrier registers. -/
def exception (j : Job) := (j.xs,j.ys,j.left,j.right)

theorem ties_exceptions :
    (exceptions (ties xs ys bs)).map exception =
      (bs.filter fun b => b.left == b.right).map fun b => (xs b,ys b,b.left,b.right) := by
  induction bs with
  | nil => rfl
  | cons b bs ih =>
    have eq (p : List Slot) (js : List Job) :
        (shift p js).map exception = js.map exception := by rw [shift,List.map_map];rfl
    change _ = List.map _ (List.filter _ (b :: bs))
    rw [List.filter_cons,ties]
    have cons (t : Job) (js : List Job) : exceptions (t::js) =
        if t.virtual then t :: exceptions js else exceptions js := List.filter_cons
    rw [cons,exceptions_shift]
    unfold Job.virtual
    dsimp only
    split <;> simp only [List.map_cons,eq,ih,exception]

end Fourier.Staircase.Exchange
