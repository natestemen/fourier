import Fourier.StaircaseFourierIndexPair

/-!
# Pricing a chronological list of index changes

The widths are public. Addresses can depend on all retained labels.
Each operation may include its own reversible layout work and fresh
factorial-digit register. The count of precision slots is independent
of the number of settings of those registers.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}

variable {b G H t : ℕ} {x y z : Image m q}

def fee (m p G u : ℕ) := G*u*(sizeBits m+p)^7

abbrev Step (p N G u : ℕ) (x y : Image m q) :=
  Block p x y (Staircase.pair N u) (fee m p G u) 2

namespace Family.Digits
variable {F : Family ι u} {n d g h : ℕ} (L : Digits F m p n d) (V : F.Wave m)
    (K : Synthesis.Routine)

def step (C : L.Control V N g) (D : L.Control V.changed N h)
    (a z : Codeword F m p n d) (U : Circuit (wires m p n d u))
    (literal : ∀ i, eval U (Routing.ket (a (F.rename i))) = Routing.ket (z i))
    (hu : u ≤ m) (hd : d ≤ sizeBits m)
    (extra : g+h+U.length ≤ G*u*(sizeBits m+p)^7) :
    Step p N (indexRate K G) u (L.initial V) (L.initial V.changed) :=
  (L.changeIndex V K C D a z U literal).limit (.refl _) (cost K hu hd extra) le_rfl

end Family.Digits

def adapt {x' y' : Image m q} (first last : Circuit q)
    (left : ∀ v, eval first (x v) = x' v) (right : ∀ v, eval last (y' v) = y v)
    (price : first.length+last.length ≤ fee m p H u) (S : Step p N G u x' y') :
    Step p N (H+G) u x y := by
  let V := ((Block.exactWord p first left).thenDo S).thenDo (Block.exactWord p last right)
  refine V.limit ?_ ?_ le_rfl
  · simp only [List.nil_append,List.append_nil];exact .refl _
  · unfold fee at *
    linarith only [price]

inductive Chain (p N G : ℕ) : Image m q → Image m q → List ℕ → Type where
  | done (x) : Chain p N G x x []
  | next {x y z : Image m q} {u : ℕ} {us : List ℕ}
      (one : Step p N G u x y) (rest : Chain p N G y z us) : Chain p N G x z (u::us)

def children (N : ℕ) (us : List ℕ) := us.flatMap (Staircase.pair N)

def Chain.block {us : List ℕ} (C : Chain p N G x y us) :
    Block p x y (children N us) (fee m p G us.sum) (2*us.length) := by
  induction C with
  | done => simpa [children,fee] using Block.pass p _
  | next one rest ih =>
    refine (one.thenDo ih).limit ?_ ?_ ?_
    · simp only [children,List.flatMap_cons];exact .refl _
    · simp only [List.sum_cons,fee];exact le_of_eq (by ring)
    · simp only [List.length_cons];omega

def widths (b : ℕ) (turn : Bool) : List ℕ :=
  let w := b/M
  let ts := if turn then (List.range (ranks w)).map (fun j => w/(j+1)) else [w]
  (List.replicate (2*Bands.slots b) ts).flatten

theorem repeated {α : Type} (f : α → List Call) (l : List α) (k : ℕ) :
    (List.replicate k l).flatten.flatMap f = copies k (l.flatMap f) := by
  induction k with
  | zero => rfl
  | succ k ih =>
    simp only [copies,List.replicate_succ,List.flatten_cons,List.flatMap_append] at ih ⊢
    rw [ih]

theorem width_calls (b : ℕ) (turn : Bool) :
    children (2*b) (widths b turn) = if turn then turns b else ends b := by
  simp only [children,widths,repeated]
  cases turn <;> simp [turns,ends,batch,List.flatMap_map]

end Fourier.Staircase.Transform.Index
