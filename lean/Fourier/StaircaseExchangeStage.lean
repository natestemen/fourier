import Fourier.StaircaseExchangeFees

/-!
# Gate charge for a chronological list of local words

Each child call is omitted from the list. Its local controls remain.
At a cut the full inner word is inserted immediately after the slot's
local changes. The two end scans charge at most one full-width scan
per enabled chunk in either bank.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream

variable {n b m d slots ties h : ℕ}

def extra (cut : Job → Circuit n) (e : Event) :=
  match cut? e with
  | none => []
  | some t => cut t

def allowance (b z : ℕ) (e : Event) := z + e.mark.toList.length * b

structure Stage (n : ℕ) where
  first : Circuit n
  events : List Event
  localWord : Event → Circuit n
  last : Circuit n

namespace Stage
variable (S : Stage n)

def body (cut : Job → Circuit n) (es : List Event) :=
  es.flatMap fun e => S.localWord e ++ extra cut e

def program (cut : Job → Circuit n) :=
  S.first ++ S.body cut S.events ++ S.last

structure Prices (b m d slots ties : ℕ) : Prop where
  schedule : Schedule slots ties S.events
  first : S.first.length ≤ 4*M*b*d
  slot : ∀ e ∈ S.events, (S.localWord e).length ≤ allowance b (Primary.cutWidth b m) e*d
  last : S.last.length ≤ 4*M*b*d

theorem extra_cost {cut : Job → Circuit n} (e : Event)
    (cost : ∀ t ∈ (cut? e).toList, (cut t).length ≤ h) :
    (extra cut e).length ≤ (cut? e).toList.length*h := by
  rw [extra]
  cases he : cut? e with
  | none => exact Nat.zero_le _
  | some t =>
    rw [Option.toList_some,List.length_singleton,Nat.one_mul]
    exact cost t (by rw [he];exact List.mem_cons_self)

theorem body_cost {cut : Job → Circuit n} (es : List Event)
    (price : ∀ e ∈ es, (S.localWord e).length ≤ allowance b (Primary.cutWidth b m) e*d)
    (cutCost : ∀ t ∈ cuts es, (cut t).length ≤ h) :
    (S.body cut es).length ≤
      (es.length*Primary.cutWidth b m + (marks es).length*b)*d + (cuts es).length*h := by
  induction es with
  | nil => simp [body,cuts,marks]
  | cons e es ih =>
    have eq : cuts (e::es) = (cut? e).toList ++ cuts es := by
      rw [cuts,List.filterMap_cons];cases cut? e <;> rfl
    have meq : marks (e::es) = e.mark.toList ++ marks es := by
      rw [marks,List.filterMap_cons];cases e.mark <;> rfl
    rw [eq] at cutCost
    have old := ih (fun a ha => price a (List.mem_cons_of_mem _ ha))
      (fun t ht => cutCost t (List.mem_append_right _ ht))
    have new := Nat.add_le_add (price e List.mem_cons_self)
      (extra_cost (cut := cut) e (fun t ht => cutCost t (List.mem_append_left _ ht)))
    rw [body,List.flatMap_cons,List.length_append,List.length_append,← body,eq,meq,
      List.length_append,List.length_append,List.length_cons]
    apply (Nat.add_le_add new old).trans
    exact le_of_eq (by unfold allowance;ring)

theorem program_cost {cut : Job → Circuit n} (a : S.Prices b m d slots ties)
    (nested : ∀ t ∈ cuts S.events, (cut t).length ≤ h) :
    (S.program cut).length ≤
      (slots*Primary.cutWidth b m + 22*M*b)*d + ties*h := by
  have cost := S.body_cost S.events a.slot nested
  rw [a.schedule.length,a.schedule.cuts] at cost
  rw [program,List.length_append,List.length_append]
  have q := Nat.mul_le_mul_right b a.schedule.marked
  have total := Nat.add_le_add (Nat.add_le_add a.first cost) a.last
  apply total.trans
  linarith only [Nat.mul_le_mul_right d q]

theorem active_cost (a : S.Prices b m d (activeCount b) 0) :
    (S.program (fun _ => [])).length ≤ (activeCount b*Primary.cutWidth b m + 22*M*b)*d := by
  simpa using S.program_cost (cut := fun _ => []) (h := 0) a (by simp)

end Stage
end Fourier.Staircase.Exchange.Budget
