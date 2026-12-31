import Fourier.StaircaseExchangeVolumes

/-!
# Exceptional charges in the padded lists

Each ordinary slot has its ribbon charge. A marked slot needs an
additional scan allowance at the full width, because it can expand
and recompress a whole chunk. The total number of such marks is
bounded independently of b. Only the two cuts trigger a nested word.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open Contents Secondary Stream
open Young.Cut.Panel (Plan)

variable {N v j b x m : ℕ} {P : Plan N}

def cut? : Event → Option Job
  | .cut t => some t
  | _ => none

def cuts (es : List Event) := es.filterMap cut?

theorem cuts_append (es fs : List Event) : cuts (es ++ fs) = cuts es ++ cuts fs :=
  List.filterMap_append

theorem cuts_grid (A : Shapes P v j) (z : ℕ) (t : Job) (rs : List Move) :
    cuts (rs.map (Stream.grid A z t)) = [] := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    have no : cut? (Stream.grid A z t r) = none := by rw [Stream.grid];split <;> rfl
    unfold cuts at *
    rw [List.map_cons,List.filterMap_cons,no];exact ih

theorem cuts_events (A : Shapes P v j) (z : ℕ) (limit : Bool → ℕ) (xs : List Slot)
    (p : Profile) (ts : List Step) :
    cuts (events A z limit xs p ts) = exceptions (forget ts) := by
  induction ts generalizing xs p with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | turn k =>
      rw [events,cuts_append,ih]
      split <;> rfl
    | meet t =>
      rw [events,cuts_append,ih,meet,show forget (Step.meet t::ts) = t::forget ts by rfl,
        show exceptions (t::forget ts) =
          (if t.virtual then t::exceptions (forget ts) else exceptions (forget ts)) by
          exact List.filter_cons]
      split
      · rfl
      · rw [cuts_grid,List.nil_append]

theorem cuts_padded (A : Shapes P v j) (z : ℕ) (limit : Bool → ℕ) (bs : List Bin) (r : ℕ) :
    cuts (padded A z limit bs r) = exceptions (sweep bs j) := by
  have empty (k : ℕ) : cuts (List.replicate k .idle) = [] := by
    induction k with
    | zero => rfl
    | succ k ih => rw [List.replicate_succ];exact ih
  rw [padded,fill,cuts_append,cuts_events,empty,List.append_nil,script_route]

theorem marks_count (A : Shapes P (blockWidth b) (chunks b)) (z : ℕ)
    (bs : List Bin) (r : ℕ) (hx : x ≤ b) (big : M ≤ b)
    (le : (exceptions (sweep bs (chunks b))).length ≤ 2) :
    (marks (padded A z (pad x b (blockWidth b)) bs r)).length ≤ 14*M := by
  have hp : ∀ d, pad x b (blockWidth b) d ≤ chunks b := pad_le hx _
  rw [padded,fill_marks,event_marks,script_length _ hp]
  have left := hp false
  have right := hp true
  have c := Mixed.chunk_count big
  have : 0 < M := by decide
  omega

structure Schedule (count ties : ℕ) (es : List Event) : Prop where
  length : es.length = count
  marked : (marks es).length ≤ 14*M
  cuts : (Budget.cuts es).length = ties

theorem outer_schedule (A : Shapes P (blockWidth b) (chunks b))
    (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m) :
    Schedule (count b) 2 (outer b m x A) := by
  refine ⟨outer_length hx big wide A,marks_count _ _ _ _ hx big ?_,?_⟩
  · rw [← List.length_map (f := exception),two_primary];exact le_rfl
  · rw [outer,cuts_padded,← List.length_map (f := exception),two_primary];rfl

theorem inner_schedule (A : Shapes P (blockWidth b) (chunks b))
    (hx : x ≤ b) (big : M ≤ b) :
    Schedule (activeCount b) 0 (Stream.inner b x A) := by
  refine ⟨inner_length hx big A,marks_count _ _ _ _ hx big ?_,?_⟩
  · rw [no_secondary];exact Nat.zero_le _
  · rw [Stream.inner,cuts_padded,no_secondary];rfl

end Fourier.Staircase.Exchange.Budget
