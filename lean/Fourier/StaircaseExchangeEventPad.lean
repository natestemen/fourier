import Fourier.StaircaseExchangeEventCount

/-!
# Public padded envelope for the two mixed streams

The capacity depends only on b. Inserting idle cells at the end leaves
both the action and the child requests unchanged. The secondary word
has the same length for every active matching, including the empty one.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Stream
open Contents Secondary Young Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {N b m x v j : ℕ} {P : Plan N} {B : Shape N}

def fill (n : ℕ) (es : List Event) := es ++ List.replicate (n-es.length) Event.idle

theorem fill_length {n : ℕ} {es : List Event} (h : es.length ≤ n) : (fill n es).length = n := by
  rw [fill,List.length_append,List.length_replicate,Nat.add_sub_of_le h]

theorem fill_marks (n : ℕ) (es : List Event) : marks (fill n es) = marks es := by
  have empty (t : ℕ) : marks (List.replicate t .idle) = [] := by
    induction t with
    | zero => rfl
    | succ t ih => rw [List.replicate_succ]; exact ih
  rw [fill,marks_append,empty,List.append_nil]

theorem fill_action (y : Chunks.File P v j) (full : Chunks.Full y)
    (K : Tie B) (f : Rule) (z n : ℕ) (es : List Event) (u : Tableau B → ℂ) :
    (fill n es).foldl (perform y full K f z) u = es.foldl (perform y full K f z) u := by
  rw [fill,List.foldl_append]
  generalize n - es.length = t
  induction t with
  | zero => rfl
  | succ t ih => rw [List.replicate_succ]; exact ih

def count (b : ℕ) := 400*M*b
def activeCount (b : ℕ) := 60*M*b

def padded (A : Shapes P v j) (z : ℕ) (limit : Bool → ℕ) (bs : List Bin) (n : ℕ) :=
  fill n (events A z limit (origin v j) start (script bs j))

def outer (b m x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :=
  padded A (Primary.cutWidth b m) (pad x b (blockWidth b))
    (primary (blockWidth b) (Primary.cutWidth b m) (bands b)) (count b)

def inner (b x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :=
  padded A 0 (pad x b (blockWidth b)) (secondary (bands b)) (activeCount b)

theorem budget (hx : x ≤ b) (big : M ≤ b) :
    3*(pad x b (blockWidth b) false + pad x b (blockWidth b) true) + 2 ≤ 14*M*b := by
  have h := pad_sum hx (block_pos big)
  have c := Mixed.chunk_count big
  have hv : 0 < M := by decide
  have bpos := hv.trans_le big
  have e : 14*M ≤ 14*M*b := Nat.le_mul_of_pos_right _ bpos
  rw [chunks] at c
  omega

theorem outer_length (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (A : Shapes P (blockWidth b) (chunks b)) :
    (outer b m x A).length = count b := by
  apply fill_length
  have hp : ∀ d, pad x b (blockWidth b) d ≤ chunks b := pad_le hx _
  rw [script_count _ _ hp,← List.length_map (f := exception),two_primary]
  apply (Nat.add_le_add (Mixed.primary_cost big wide A) (budget hx big)).trans
  rw [count]
  exact le_of_eq_of_le (by ring : 376*M*b + 14*M*b = 390*M*b)
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide)))

theorem inner_length (hx : x ≤ b) (big : M ≤ b)
    (A : Shapes P (blockWidth b) (chunks b)) :
    (inner b x A).length = activeCount b := by
  apply fill_length
  have hp : ∀ d, pad x b (blockWidth b) d ≤ chunks b := pad_le hx _
  rw [script_count _ _ hp,no_secondary]
  apply (Nat.add_le_add (Mixed.active_cost big A)
    ((Nat.add_le_add_left (show ([] : List Job).length ≤ 2 by decide) _).trans (budget hx big))).trans
  rw [activeCount]
  exact le_of_eq_of_le (by ring : 40*M*b + 14*M*b = 54*M*b)
    (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _ (by decide)))

def scan (m b x : ℕ) (active : List Call) (es : List Event) :=
  let v := blockWidth b
  let k := (enabled (pad x b v) (chunks b)).length
  let ends := copies k (Staircase.pair m v)
  ends ++ (marks es).flatMap (Request.calls m v active) ++ ends

theorem inner_scan (m b x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :
    scan m b x [] (inner b x A) = insideCalls m b x := by
  simp only [scan,inner,padded,fill_marks,event_marks]
  rfl

theorem outer_scan (m b x : ℕ) (A : Shapes P (blockWidth b) (chunks b)) :
    scan m b x (insideCalls m b x) (outer b m x A) = largeCalls m b x := by
  simp only [scan,outer,padded,fill_marks,event_marks]
  rfl

theorem outer_fits (hx : x ≤ b) (big : M ≤ b) (dense : m^3 < b^8)
    (A : Shapes P (blockWidth b) (chunks b)) :
    FitsCalls ⟨.exchange,b,m⟩ (scan m b x (insideCalls m b x) (outer b m x A)) := by
  rw [outer_scan]
  exact large_fits hx big dense

end Fourier.Staircase.Exchange.Stream
