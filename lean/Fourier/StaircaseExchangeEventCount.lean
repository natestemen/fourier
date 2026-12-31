import Fourier.StaircaseExchangeEvents

/-!
# Counts and recursive requests of the flattened stream

The stream order is the order of the ribbon program, including its
adjoint in a vertical-first encounter. Erasing the individual ribbon
events recovers exactly the chronological request list.
-/

namespace Fourier.Staircase.Exchange.Stream
open Contents Secondary Young.Cut.Panel

variable {N v j : ℕ} {P : Plan N} (A : Shapes P v j) (z : ℕ) (limit : Bool → ℕ)

def marks (es : List Event) := es.filterMap Event.mark

theorem marks_append (es fs : List Event) : marks (es ++ fs) = marks es ++ marks fs :=
  List.filterMap_append

theorem marks_grid (t : Job) (rs : List Move) :
    marks (rs.map (grid A z t)) = [] := by
  induction rs with
  | nil => rfl
  | cons r rs ih =>
    unfold marks at *
    have off : Event.mark (grid A z t r) = none := by rw [grid];split <;> rfl
    rw [List.map_cons,List.filterMap_cons,off]
    exact ih

theorem marks_meet (t : Job) :
    marks (meet A z t) = (request limit (.meet t)).toList := by
  rw [meet,request]
  split
  · rfl
  · exact marks_grid A z t _

theorem requests_cons (t : Step) (ts : List Step) :
    requests limit (t::ts) = (request limit t).toList ++ requests limit ts := by
  rw [requests,List.filterMap_cons]
  cases request limit t <;> rfl

theorem event_marks (xs : List Slot) (p : Profile) (ts : List Step) :
    marks (events A z limit xs p ts) = requests limit ts := by
  induction ts generalizing xs p with
  | nil => rfl
  | cons t ts ih =>
    rw [requests_cons]
    cases t with
    | meet t => rw [events,marks_append,marks_meet A z limit,ih]
    | turn k =>
      rw [events,marks_append,ih,request]
      split <;> rfl

theorem meet_length (t : Job) :
    (meet A z t).length = Mixed.cells A z t + (request limit (.meet t)).toList.length := by
  rw [meet,Mixed.cells,request]
  split
  · rfl
  · rw [List.length_map,Primary.Pair.ribbons_count]
    rfl

theorem event_count (xs : List Slot) (p : Profile) (ts : List Step) :
    (events A z limit xs p ts).length =
      Mixed.cost A z (forget ts) + (requests limit ts).length := by
  induction ts generalizing xs p with
  | nil => rfl
  | cons t ts ih =>
    rw [requests_cons,List.length_append]
    cases t with
    | meet t =>
      rw [events,List.length_append,meet_length A z limit,ih,
        show forget (Step.meet t::ts) = t::forget ts by rfl,
        Mixed.cost,Mixed.cost,List.map_cons,List.sum_cons]
      omega
    | turn k =>
      rw [events,List.length_append,ih,request,
        show forget (Step.turn k::ts) = forget ts by rfl]
      split <;> simp only [List.length_cons,List.length_nil,Option.toList_some,Option.toList_none]
        <;> omega

theorem script_length {j : ℕ} (hp : ∀ d, limit d ≤ j) (bs : List Bin) :
    (requests limit (script bs j)).length =
      3*(limit false+limit true) + (exceptions (sweep bs j)).length := by
  simp only [requests_script limit hp,List.length_append,List.length_replicate]
  omega

theorem script_count {limit : Bool → ℕ} (hp : ∀ d, limit d ≤ j) (bs : List Bin) :
    (events A z limit (origin v j) start (script bs j)).length =
      Mixed.cost A z (sweep bs j) +
        (3*(limit false+limit true) + (exceptions (sweep bs j)).length) := by
  rw [event_count,script_route,script_length limit hp]

end Fourier.Staircase.Exchange.Stream
