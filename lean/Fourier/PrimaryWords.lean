import Fourier.PrimaryPieces

/-!
# Primary signed piece words

Flatten the complete slabs in their saved order, their signed lines
in reading order and each line's pieces in natural order. The result
tiles the original interval exactly, including its last partial
slab. The public numbers of slots do not depend on the saved shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Carrier.Circuit Layout Strip

variable {N b z : ℕ} {X : Type} {P : Plan N} {D : Action N X} {v : X → ℂ}

theorem Chain.collect {n : ℕ} {σ : Orientation} (f : ℕ → ℕ) (g : Fin n → List ℕ)
    (h : ∀ i, Chain D σ v (f i.val) (g i) (f (i.val+1))) :
    Chain D σ v (f 0) ((List.finRange n).flatMap g) (f n) := by
  induction n generalizing f with
  | zero => exact .nil _
  | succ n ih =>
    rw [List.finRange_succ,List.flatMap_cons,List.flatMap_map]
    exact (h 0).append (ih (fun j => f (j+1)) _ (fun k => h k.succ))

variable (A : Saved P b) (i : Key b) (l : Fin (t b)) (d : Orientation)

def pieceLine (z : ℕ) (r : Fin (Reading.count b)) (k : ℕ) :=
  pieces z (w b / (k+1)) (Reading.length d (tile A i l r).val k)

def slabWord (z : ℕ) (r : Fin (Reading.count b)) :=
  (List.range (cap (w b) l d)).flatMap (pieceLine A i l d z r)

def word (z : ℕ) :=
  (List.finRange (Reading.count b)).flatMap (slabWord A i l d z)

theorem length_fit (r : Fin (Reading.count b)) (k : ℕ) :
    Reading.length d (tile A i l r).val k ≤ w b / (k+1) :=
  Reading.harmonic (shape A i) (w := w b) (min_le_left _ _) _ _ _ _ _

theorem filled (r : Fin (Reading.count b)) :
    Reading.offset d (tile A i l r).val (cap (w b) l d) = size A i l r := by
  change (YoungDiagram.cells _ |>.filter _).card = (tile A i l r).val.card
  apply congrArg Finset.card
  apply Finset.filter_true_of_mem
  intro a ha
  have e := Reading.slab_caps (shape A i) (w := w b) (min_le_left _ _) (j := l)
    _ _ _ ha
  cases d
  · exact e.2
  · exact e.1

theorem slab_chain (pos : 0 < z) {xs : List Slot} (sig : Physical D A i l xs d v)
    (r : Fin (Reading.count b)) :
    Chain D d v (location A i l r xs) (slabWord A i l d z r)
      (location A i l r xs + size A i l r) := by
  have partial' (k : ℕ) : Chain D d v (location A i l r xs)
      ((List.range k).flatMap (pieceLine A i l d z r))
      (location A i l r xs + Reading.offset d (tile A i l r).val k) := by
    induction k with
    | zero => simp [Reading.offset];exact .nil _
    | succ k ih =>
      rw [List.range_succ,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
        List.append_nil,Reading.offset_next,← Nat.add_assoc]
      exact ih.append (piece_chain (sig r k) pos (length_fit _ _ _ _ _ _))
  have e := partial' (cap (w b) l d)
  rwa [filled] at e

theorem word_chain (sch : Schedule b) (pos : 0 < z) {xs : List Slot}
    (sig : Physical D A i l xs d v) :
    let a := Secondary.start (volume A) (tag i l) P.a xs
    Chain D d v a (word A i l d z) (a + volume A (tag i l)) := by
  let a := Secondary.start (volume A) (tag i l) P.a xs
  let f (k : ℕ) := a + delta (shape A i) b l k
  have e : Chain D d v (f 0) (word A i l d z) (f (Reading.count b)) := by
    apply Chain.collect
    intro r
    have next : f (r.val+1) = location A i l r xs + size A i l r := by
      have u := delta_eq (shape A i) b l r
      have g := delta_eq (shape A i) b l (r.val+1)
      have inc := Reading.position_next (shape A i) b l r
      unfold f location size a
      omega
    rw [next]
    exact slab_chain A i l d pos sig _
  have zero : f 0 = a := by simp [f,delta]
  have last : f (Reading.count b) = a + volume A (tag i l) := by
    rw [width_tag]
    unfold f delta
    rw [← span (shape A i) sch (min_le_left _ _),Nat.add_sub_cancel_left]
  rwa [zero,last] at e

theorem short {k : ℕ} (h : k ∈ word A i l d z) : k ≤ z := by
  obtain ⟨r,_,hr⟩ := List.mem_flatMap.mp h
  obtain ⟨l,_,hl⟩ := List.mem_flatMap.mp hr
  exact pieces_small hl

end Fourier.Primary
