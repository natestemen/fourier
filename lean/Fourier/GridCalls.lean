import Fourier.GridExecution

/-!
# Recursive calls in the actual saved-file order

Saving executes the tail first. Restoration starts at the head.
Entering a meeting visits left then right, and departure reverses
both lists. Erasing the addresses gives a single chronological list
for every shape file, including empty chunks and idle slab tags.
-/

namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Contents.Reading Contents.Reading.Bank Layout FrameOrder
variable {b n : ℕ} {α : Type}

def callsAt (w : ℕ) (xs : List α) : List Frame :=
  xs.flatMap (fun _ => extraction w ++ (extraction w).reverse)

theorem calls_length (v : ℕ) (xs : List α) :
    callsAt v xs = changes v xs.length := by
  induction xs with
  | nil => rfl
  | cons a xs ih =>
    rw [callsAt,List.flatMap_cons,← callsAt,ih,List.length_cons,changes,changes,
      List.replicate_succ,List.flatten_cons]

def tags (p : Task b) :=
  bandTags (meeting p).left.band ++ bandTags (meeting p).right.band

def localCalls (p : Task b) :=
  callsAt (u b) (tags p) ++ callsAt (u b) (tags p).reverse

theorem local_eq (p : Task b) :
    localCalls p = encounter (u b) (t b) (J (t b)) false := by
  have len : (tags p).length = 2 * (2 * J (t b) + 1) := by
    simp only [tags,bandTags,List.length_append,List.length_ofFn,Contents.Reading.count,two_mul]
  simp only [localCalls,calls_length,List.length_reverse,len,encounter,
    Bool.false_eq_true,if_false,List.append_nil]

def traceCalls {a f : Frontier} {ps : List (Task b)} :
    Trace n a ps f → List Frame
  | .nil _ => []
  | .step (p := p) _ tail => localCalls p ++ traceCalls tail

theorem trace_eq {a f : Frontier} {ps : List (Task b)} (d : Trace n a ps f) :
    traceCalls d = (List.replicate ps.length false).flatMap
      (encounter (u b) (t b) (J (t b))) := by
  induction d with
  | nil => rfl
  | step h tail ih =>
    rw [traceCalls,local_eq,ih,List.length_cons,List.replicate_succ,List.flatMap_cons]

variable (sch : Schedule b) (small : n ≤ b) (m : Record n b)

noncomputable def bankCalls :=
  callsAt (w b) (keys b).reverse ++ traceCalls (plan sch small m) ++ callsAt (w b) (keys b)

theorem bank_eq : bankCalls sch small m = gridCalls b := by
  rw [bankCalls,calls_length,calls_length,List.length_reverse,keys_size,trace_eq,count_pairs]
  rfl

set_option exponentiation.threshold 8192 in
theorem bank_order (big : 2^4096 < b) :
    Children ⟨Kind.grid,b⟩ (bankCalls sch small m) ∧
    Children ⟨Kind.grid,b⟩ (bankCalls sch small m).reverse := by
  rw [bank_eq]
  exact ⟨grid_order big,grid_adjoint big⟩

end Fourier.RectangleSchedule.UnitGrid.Chunks
