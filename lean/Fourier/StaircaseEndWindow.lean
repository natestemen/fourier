import Fourier.StaircaseEndValues

/-!
# The three input words of an endpoint update

Only the key, the value and a neighboring key of one physical edge are
needed. Reading the opposite physical direction just changes the wire
numbers. The missing neighbor at either end behaves like a zero key.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip CliffordT CliffordT.Boolean.Compare LocalRows

variable {k q b : ℕ} {s : Orientation}

abbrev Source (b q : ℕ) := Fin (sizeBits b) → Fin q
abbrev Pairs (b q k : ℕ) := Fin k → Fin (LocalRows.width b) → Fin q

structure Window (b q : ℕ) where
  first : Source b q
  second : Source b q
  other : Option (Source b q)

namespace Window

variable (D : Window b q) (tag : Bits q)

def read : Cell :=
  (Boolean.Compare.value (tag ∘ D.first),Boolean.Compare.value (tag ∘ D.second))

def enabled :=
  0 < (D.read tag).1 ∧ ((D.other.map (fun j => Boolean.Compare.value (tag ∘ j))).getD 0)
    ≠ (D.read tag).1

end Window

def next (left : Bool) (i : Fin k) : Option (Fin k) :=
  if left then
    if h : 0 < i.val then some ⟨i.val-1,by omega⟩ else none
  else if h : i.val+1 < k then some ⟨i.val+1,h⟩ else none

theorem neighbor (left : Bool) (i j : Fin k) :
    next left i = some j ↔ near left i j := by
  cases left <;> simp only [next,near,if_true,if_false,Bool.false_eq_true] <;>
    split <;> simp only [Option.some.injEq,Fin.ext_iff,reduceCtorEq] <;> try omega
  all_goals exact iff_of_false id (by omega)

def keyWire (s : Orientation) (a : Pairs b q k) (i : Fin k) : Source b q :=
  a (source s i) ∘ (if s = .vertical then Fin.natAdd (sizeBits b) else Fin.castAdd (sizeBits b))

def colWire (s : Orientation) (a : Pairs b q k) (i : Fin k) : Source b q :=
  a (source s i) ∘ (if s = .vertical then Fin.castAdd (sizeBits b) else Fin.natAdd (sizeBits b))

def window (s : Orientation) (a : Pairs b q k) (left : Bool) (i : Fin k) : Window b q :=
  ⟨keyWire s a i,colWire s a i,(next left i).map (keyWire s a)⟩

variable (s : Orientation) (a : Pairs b q k) (tag : Bits q)

def stream (i : Fin k) := rotate s (coordinates b (tag ∘ a (source s i)))

theorem read (left : Bool) (i : Fin k) :
    (window s a left i).read tag = stream s a tag i := by
  cases s <;> simp only [Window.read,window,stream,keyWire,colWire,LocalRows.coordinates,rotate,if_true,
    reduceCtorEq,if_false,Prod.swap] <;> rfl

theorem trigger (left : Bool) (i : Fin k) :
    (window s a left i).enabled tag ↔ mark (stream s a tag) left i := by
  rw [Window.enabled,read,mark,active]
  apply and_congr_right
  intro pos
  change (((next left i).map (keyWire s a)).map _).getD 0 ≠ _ ↔ _
  cases e : next left i with
  | none =>
    simp only [Option.map_none,Option.getD_none]
    exact iff_of_true (ne_of_lt pos) (fun j hit =>
      ((show (none : Option (Fin k)) = some j by rw [← e]; exact (neighbor _ _ _).mpr hit).symm
        |> Option.some_ne_none j).elim)
  | some j =>
    have t : Boolean.Compare.value (tag ∘ keyWire s a j) = (stream s a tag j).1 :=
      congrArg Prod.fst (read s a tag left j)
    rw [Option.map_some,Option.map_some,Option.getD_some,t]
    refine ⟨fun h l hl => ?_,fun h => h j ((neighbor _ _ _).mp e)⟩
    rw [near_unique hl ((neighbor _ _ _).mp e)]
    exact h

theorem stream_eq {F : Finset Cell}
    (ok : ∀ i, coordinates b (tag ∘ a i) = Store.position F i.val) :
    stream s a tag = data s F := by
  funext i
  rw [stream,ok,data]

end Fourier.Staircase.Profile.EdgeScan
