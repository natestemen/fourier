import Fourier.StaircaseExchangePadding

/-!
# Recursive sites of the exchange script

Only two types of steps can invoke extraction recursively. An in-range
turn uses a batch on the current chunk. An entire tied group uses a
fresh ordinary sweep. The counts and order below are obtained by
traversing the same list of steps as the tableau action.
-/

namespace Fourier.Staircase.Exchange
open Secondary

inductive Request where
  | batch
  | active

variable (p : Bool → ℕ)

def request : Step → Option Request
  | .turn i => if i.2 < p i.1 then some .batch else none
  | .meet t => if t.virtual then some .active else none

def requests (ts : List Step) := ts.filterMap (request p)

theorem requests_append (ts us : List Step) :
    requests p (ts ++ us) = requests p ts ++ requests p us :=
  List.filterMap_append

theorem requests_lift (xs : List Slot) (ts : List Step) :
    requests p (lift xs ts) = requests p ts := by
  have eq : request p ∘ Step.shift xs = request p := by funext s; cases s <;> rfl
  rw [requests,lift,List.filterMap_map,eq]
  rfl

theorem requests_adjoint (ts : List Step) :
    requests p (adjoint ts) = (requests p ts).reverse := by
  have eq : request p ∘ Step.flip = request p := by
    funext s
    cases s with
    | turn => rfl
    | meet t =>
      obtain ⟨_,_,_,l,r⟩ := t
      cases l <;> cases r <;> rfl
  rw [requests,adjoint,List.filterMap_map,eq,List.filterMap_reverse]
  rfl

theorem requests_loop (js : List Job) :
    requests p (loop js) = List.replicate (exceptions js).length .active := by
  induction js with
  | nil => rfl
  | cons j js ih =>
    unfold loop requests exceptions at *
    rw [List.map_cons,List.filterMap_cons,request,List.filter_cons]
    rw [List.filterMap_map] at ih
    by_cases h : j.virtual <;> simp only [h,if_true] <;>
      simp [List.replicate_succ] <;> exact ih

def paid (d : Bool) (cs : List ℕ) := (cs.filter fun i => i < p d).length

theorem paid_rev (d : Bool) (cs : List ℕ) : paid p d cs.reverse = paid p d cs := by
  simp [paid,List.filter_reverse]

theorem requests_turn (d : Bool) (c : ℕ) (cs : List ℕ) :
    List.replicate (paid p d cs) Request.batch ++ requests p [.turn (d,c)] =
      List.replicate (paid p d (c::cs)) .batch := by
  by_cases h : c < p d
  · simp only [paid,requests,request,List.filter_cons,List.filterMap_cons,h,
      decide_true,if_true,List.length_cons,List.filterMap_nil]
    rw [List.replicate_add]; rfl
  · simp [paid,requests,request,h]

theorem requests_incoming (d : Bool) (bs : List Bin) (cs : List ℕ) :
    requests p (incoming d bs cs) = List.replicate (paid p d cs) .batch := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [incoming,requests_append,requests_append,requests_lift,ih,
      requests_loop,merge_pure,List.length_nil,List.replicate_zero,List.append_nil,requests_turn]

theorem requests_outgoing (d : Bool) (bs : List Bin) (cs : List ℕ) :
    requests p (outgoing d bs cs) = List.replicate (paid p d cs) .batch := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [outgoing,requests_append,requests_append,ih,
      requests_loop,merge_pure,List.length_nil,List.replicate_zero,List.append_nil,requests_turn]

theorem requests_change (d : Bool) (cs : List ℕ) :
    requests p (change d cs) = List.replicate (paid p d cs) .batch := by
  induction cs with
  | nil => rfl
  | cons c cs ih =>
    rw [show change d (c::cs) = change d cs ++ [.turn (d,c)] by simp [change],
      requests_append,ih,requests_turn]

theorem paid_range (d : Bool) {j : ℕ} (hj : p d ≤ j) :
    paid p d (List.range j) = p d := by
  induction j,hj using Nat.le_induction with
  | base =>
    rw [paid,List.filter_eq_self.mpr (by intro i hi; simpa using List.mem_range.mp hi),
      List.length_range]
  | succ j hj ih =>
    simp only [paid,List.range_succ,List.filter_append] at ih ⊢
    simpa [Nat.not_lt.mpr hj] using ih

theorem requests_first {j : ℕ} (hj : ∀ d, p d ≤ j) (d : Bool) (bs : List Bin) :
    requests p (first d bs (List.range j)) = List.replicate (p false+p true) .batch := by
  rw [first,requests_append,requests_outgoing,requests_lift,requests_incoming,
    paid_rev,paid_range p d (hj _),paid_range p _ (hj _),← List.replicate_add]
  cases d
  · rfl
  · exact congrArg (List.replicate · Request.batch) (Nat.add_comm _ _)

theorem requests_pivot {j : ℕ} (hj : ∀ d, p d ≤ j) :
    requests p (pivot (List.range j)) = List.replicate (p false+p true) .batch := by
  rw [pivot,requests_append,requests_change,requests_change,
    paid_range p _ (hj _),paid_range p _ (hj _),List.replicate_add]

theorem requests_weak (bs : List Bin) (j : ℕ) :
    requests p (weakPart bs (List.range j)) =
      List.replicate (exceptions (sweep bs j)).length .active := by
  rw [weakPart,requests_append,requests_loop,requests_loop,back_pure (merge_pure _ _ _),
    List.length_nil,List.replicate_zero,List.append_nil]
  dsimp only [sweep]
  rw [exceptions_append,exceptions_append,collect_pure,back_pure (collect_pure true bs _),
    List.nil_append,List.append_nil,center_exceptions]

theorem requests_script {j : ℕ} (hj : ∀ d, p d ≤ j) (bs : List Bin) :
    requests p (script bs j) =
      let ts := List.replicate (p false+p true) Request.batch
      ts ++ ts ++ List.replicate (exceptions (sweep bs j)).length .active ++ ts := by
  simp only [script,requests_append,requests_first p hj,requests_pivot p hj,
    requests_weak,requests_adjoint,List.reverse_replicate,strictPart,requests_loop,merge_pure,
    List.length_nil,List.replicate_zero,List.append_nil]

end Fourier.Staircase.Exchange
