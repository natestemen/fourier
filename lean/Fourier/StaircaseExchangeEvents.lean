import Fourier.StaircaseExchangeCompressed
import Fourier.StaircaseExchangeMixedSweep

/-!
# Flattening the actual exchange into a public stream of events

Each nonrecursive mixed operation in this stream is a single ribbon
on a named interval. Its descriptor contains three integers and one
orientation. The two other meaningful events are a ranked change at
the current chunk positions and one complete virtual cut. Neither
the descriptors nor the masks depend on a Young amplitude.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Stream
open Contents Secondary Young Carrier.Circuit
open Young.Cut.Panel (Plan)

inductive Event where
  | ribbon (a h k : ℕ) (d : Strip.Orientation)
  | batch (xs : List Slot) (sign : Bool) (k : Name)
  | cut (t : Job)
  | idle

variable {N v j : ℕ} {P : Plan N} {B : Shape N}

def Event.mark : Event → Option Request
  | .batch .. => some .batch
  | .cut _ => some .active
  | _ => none

def grid (A : Shapes P v j) (z : ℕ) (t : Job) (r : Move) : Event :=
  if t.Fits A then
    let p := t.operands A z
    .ribbon (t.base A + width p.weight r.pre) (p.weight r.x) (p.weight r.y) (p.sign r.x.side)
  else .idle

def meet (A : Shapes P v j) (z : ℕ) (t : Job) :=
  if t.virtual then [Event.cut t]
  else (t.operands A z).ribbons.map (grid A z t)

def events (A : Shapes P v j) (z : ℕ) (limit : Bool → ℕ) :
    List Slot → Profile → List Step → List Event
  | _,_,[] => []
  | xs,p,.turn k::ts =>
    (if k.2 < limit k.1 then [Event.batch xs (p k) k] else []) ++
      events A z limit xs (toggle p k) ts
  | xs,p,.meet t::ts =>
    meet A z t ++ events A z limit (advance xs t.moves) p ts

variable (m : Chunks.File P v j) (full : Chunks.Full m)
    (K : Tie B) (f : Rule) (z : ℕ)

def perform (u : Tableau B → ℂ) : Event → Tableau B → ℂ
  | .ribbon a h k d =>
    if fit : a+(h+k) ≤ N then DiagramWindow.Ribbon.circuit a h k fit B d u else u
  | .batch xs sign k => pivotAt (young B) f (fun _ => sign) m full xs k u
  | .cut t => t.apply B K (Chunks.savedShapes m full) z u
  | .idle => u

theorem pivot (xs : List Slot) (p : Profile) (k : Name) (u : Tableau B → ℂ) :
    perform m full K f z u (.batch xs (p k) k) = pivotAt (young B) f p m full xs k u := by
  rw [perform,pivotAt,pivotAt]
  split
  next h =>
    let i : Chunks.Key j := (k.1,⟨k.2,h⟩)
    have old : dirs f (fun _ => p k) i = dirs f p i := rfl
    have new : dirs f (toggle (fun _ => p k) k) i = dirs f (toggle p k) i := by
      funext l
      simp [dirs,show name i = k by rfl,toggle_at]
    dsimp only
    rw [old,new]
  · rfl

theorem grid_action (t : Job) (fit : t.Fits (Chunks.savedShapes m full)) (r : Move)
    (u : Tableau B → ℂ) :
    let A := Chunks.savedShapes m full
    let p := t.operands A z
    perform m full K f z u (grid A z t r) =
      DiagramWindow.Ribbon.gate B p.weight (t.base A) p.sign u r := by
  dsimp only
  rw [grid,if_pos fit]
  rfl

theorem meet_action (t : Job) (u : Tableau B → ℂ) :
    let A := Chunks.savedShapes m full
    (meet A z t).foldl (perform m full K f z) u = t.apply B K A z u := by
  intro A
  rw [meet]
  split
  · rfl
  next mixed =>
    rw [List.foldl_map,Job.apply]
    split
    next fit =>
      have ext : (fun a r => perform m full K f z a (grid A z t r)) =
          DiagramWindow.Ribbon.gate B (t.operands A z).weight (t.base A) (t.operands A z).sign :=
        funext fun a => funext fun r => grid_action m full K f z t fit r a
      rw [ext]
      rfl
    next off =>
      simp only [grid,if_neg off,perform]
      induction (t.operands A z).ribbons with
      | nil => rfl
      | cons a as ih => exact ih

theorem events_action (limit : Bool → ℕ) (xs : List Slot) (p : Profile) (ts : List Step)
    (u : Tableau B → ℂ) :
    (events (Chunks.savedShapes m full) z limit xs p ts).foldl (perform m full K f z) u =
      Compressed.run B K z f limit m full xs p ts u := by
  induction ts generalizing u xs p with
  | nil => rfl
  | cons t ts ih =>
    cases t with
    | meet t =>
      rw [events,List.foldl_append,meet_action,ih,Compressed.run]
    | turn k =>
      rw [events,List.foldl_append,ih,Compressed.run]
      split
      · rw [List.foldl_cons,List.foldl_nil,pivot]
      · rfl

end Fourier.Staircase.Exchange.Stream
