import Fourier.SecondaryRibbonInput
import Fourier.SecondarySigned

/-!
# Signed-ribbon preconditions and child order of the secondary circuit

The chronological list contains the two banks of saves and restores,
one padded change per named band at the beginning of each stage,
and all local band crossings. The child projection is the existing
frame recurrence; local ribbon exchanges introduce no recursive
child call. The signed-input lemma applies at *each* local exchange.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open FrameOrder Young Young.Cut.Panel Contents Carrier.Circuit Layout

/-- Current and previous orientations determine the direct change.
An unchanged orientation occupies an idle slot. -/
inductive Operation (j : ℕ)
  | save (i : Chunks.Key j)
  | change (x : Slot) (vertical : Bool)
  | cross (c : Crossing)
  | restore (i : Chunks.Key j)

def Operation.calls {j : ℕ} (v : ℕ) : Operation j → List Frame
  | .save _ | .change _ _ | .restore _ => extraction v ++ (extraction v).reverse
  | .cross _ => []

def operations (s j : ℕ) (r : Stage) : List (Operation j) :=
  (initial false s j).map (fun x => .change x (r.vertical x)) ++
  (marked r.vertical r.moves).map Operation.cross

def timeline (s j : ℕ) :=
  (Chunks.keys j).reverse.map Operation.save ++
    (schedule s j).flatMap (operations s j) ++ (Chunks.keys j).map Operation.restore

theorem operations_calls (v s j : ℕ) (r : Stage) :
    (operations s j r).flatMap (Operation.calls v) = changes v (2*j*s) := by
  simp only [operations,List.flatMap_append,List.flatMap_map,
    Operation.calls]
  simp only [List.flatMap_def,List.map_const',initial_length,changes]
  simp

theorem timeline_exact (v s j : ℕ) :
    (timeline s j).flatMap (Operation.calls v) = FrameOrder.secondary v s j := by
  rw [timeline,List.flatMap_append,List.flatMap_append,List.flatMap_assoc]
  simp only [operations_calls,List.flatMap_map,Operation.calls]
  simp only [List.flatMap_def,List.map_const',List.length_reverse,Chunks.keys_length,
    stage_count,FrameOrder.secondary,changes,List.length_range]

theorem secondary_calls (v s j : ℕ) :
    ((timeline s j).flatMap (Operation.calls v)).length =
      2*(8*j + (s^2 + 4*s + 1)*(4*j*s)) := by
  rw [timeline_exact]
  simp only [FrameOrder.secondary,changes,List.length_append,List.flatMap_def,
    List.map_const',List.length_range,List.length_flatten,List.map_replicate,
    List.sum_replicate,extraction,List.length_reverse,List.length_cons,List.length_nil,
    smul_eq_mul]
  ring

variable {N b : ℕ} {P : Plan N} {X : Type} {D : Action N X}
    {prev : List Stage} {q : Slot → Bool} {ms : List Move} {p : List Slot} {x y : Slot}

theorem signed_call (law : Law D) (sch : Schedule b) (left : P.x ≤ w b) (right : P.y ≤ w b)
    (m : Chunks.File P (u b) (J (t b))) (full : Chunks.Full m) (z : X → ℂ)
    (atBand : Occurs (t b) (J (t b)) prev q ms ⟨p,x,y⟩)
    {before after : List Move} {pre : List Slot} {i k : Slot}
    (atRun : (Crossing.mk q ⟨p,x,y⟩).ribbons (u b) = before ++ ⟨pre,i,k⟩ :: after) :
    let A := Chunks.savedShapes m full
    let c := Crossing.mk q ⟨p,x,y⟩
    let a := c.base A + width (c.length A) pre
    let input := c.before A D before (Chunks.atMove D m full (t b) prev q ms z)
    c.sign i.side ≠ c.sign k.side ∧
    SignedAt D a (c.length A i) (c.sign i.side) input ∧
    SignedAt D (a+c.length A i) (c.length A k) (c.sign k.side) input := by
  obtain ⟨r,nd,fit,hx,hy,mix⟩ := Chunks.ready D m full law (stop sch)
    (layout sch left right _) atBand z
  exact (Crossing.mk q ⟨p,x,y⟩).operands (Chunks.savedShapes m full) law mix
    (r := r) nd fit hx hy atRun

end Fourier.Secondary
