import Fourier.StaircaseExchangeLocal

/-!
# Synchronizing recursive slots across control sectors

Padding just at the end makes the total length public. The positions
of recursive invocations can still depend on the shape. Here we pad
each run of ordinary cells up to the same capacity. There are at most
14M + 1 such runs. Both the recursive controls and the action are
preserved exactly, with no dependence on the cell amplitudes.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Stream
open Contents Young Secondary Carrier.Circuit Budget
open Young.Cut.Panel (Plan)

variable {N v j : ℕ} {P : Plan N} {B : Shape N}

def align (n : ℕ) : ℕ → List Event → List Event
  | k, [] => List.replicate k .idle
  | k, e::es =>
    match e.mark with
    | none => e :: align n (k-1) es
    | some _ => List.replicate k .idle ++ e :: align n n es

def layout (n k : ℕ) (rs : List Request) :=
  List.replicate k (none : Option Request) ++
    rs.flatMap (fun r => some r :: List.replicate n none)

theorem layout_length (n k : ℕ) (rs : List Request) :
    (layout n k rs).length = k + rs.length*(n+1) := by
  unfold layout
  rw [List.length_append,List.length_replicate]
  congr 1
  induction rs with
  | nil => simp
  | cons r rs ih =>
    rw [List.flatMap_cons,List.length_append,List.length_cons,List.length_replicate,ih,
      List.length_cons,Nat.succ_mul,Nat.add_comm]

theorem layout_eq (n k : ℕ) (es : List Event) (h : es.length ≤ k) (cap : k ≤ n) :
    (align n k es).map Event.mark = layout n k (marks es) := by
  induction es generalizing k with
  | nil => simp [align,layout,marks,Event.mark]
  | cons e es ih =>
    have rest : es.length ≤ k-1 := by rw [List.length_cons] at h;omega
    rw [align,marks,List.filterMap_cons]
    cases he : e.mark with
    | none =>
      rw [List.map_cons,he,ih _ rest (by omega)]
      cases k with
      | zero => simp at h
      | succ k => rw [layout,layout,List.replicate_succ];rfl
    | some r =>
      rw [List.map_append,List.map_replicate,List.map_cons,he,ih n (by omega) le_rfl]
      rw [layout,layout,List.flatMap_cons,List.cons_append]
      rfl

theorem align_marks (n k : ℕ) (es : List Event) :
    marks (align n k es) = marks es := by
  have empty (t : ℕ) : marks (List.replicate t .idle) = [] := by
    induction t with
    | zero => rfl
    | succ t ih => rw [List.replicate_succ];exact ih
  have cons (e : Event) (xs : List Event) :
      marks (e::xs) = e.mark.toList ++ marks xs := by
    rw [marks,List.filterMap_cons];cases e.mark <;> rfl
  induction es generalizing k with
  | nil => exact empty k
  | cons e es ih =>
    rw [align,cons e es]
    split
    · rw [cons,ih]
    · rw [marks_append,empty,List.nil_append,cons,ih]

theorem align_cuts (n k : ℕ) (es : List Event) :
    cuts (align n k es) = cuts es := by
  have empty (t : ℕ) : cuts (List.replicate t .idle) = [] := by
    induction t with
    | zero => rfl
    | succ t ih => rw [List.replicate_succ];exact ih
  have cons (e : Event) (xs : List Event) :
      cuts (e::xs) = (cut? e).toList ++ cuts xs := by
    rw [cuts,List.filterMap_cons];cases cut? e <;> rfl
  induction es generalizing k with
  | nil => exact empty k
  | cons e es ih =>
    rw [align,cons e es]
    split
    · rw [cons,ih]
    · rw [cuts_append,empty,List.nil_append,cons,ih]

theorem align_action (y : Chunks.File P v j) (full : Chunks.Full y)
    (K : Tie B) (f : Rule) (z n k : ℕ) (es : List Event) (u : Tableau B → ℂ) :
    (align n k es).foldl (perform y full K f z) u =
      es.foldl (perform y full K f z) u := by
  have empty (t : ℕ) (w : Tableau B → ℂ) :
      (List.replicate t Event.idle).foldl (perform y full K f z) w = w := by
    induction t with
    | zero => rfl
    | succ t ih => rw [List.replicate_succ];exact ih
  induction es generalizing k u with
  | nil => exact empty k u
  | cons e es ih =>
    rw [align]
    split
    · rw [List.foldl_cons,ih,List.foldl_cons]
    · rw [List.foldl_append,empty,List.foldl_cons,ih,List.foldl_cons]

end Fourier.Staircase.Exchange.Stream
