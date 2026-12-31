import Fourier.StaircaseMeetingTasks

/-!
# Bitwise overlay of a sector label and a local address

Both inputs can be computed from the original data. The last pass
uses one XOR per bit, including the positions reserved as zeros.
-/

noncomputable section
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge.CanWrite
open CliffordT CliffordT.Boolean Port.Join

variable {α : Type} {n k u v w : ℕ} {x : α → Bits n} {y z : α → Bits k}

private theorem addBits (a b : Fin k → Fin n) :
    ∃ p : Program n k, ∀ (t : Bits n) (i : Fin k),
      p.values t (Fin.natAdd n i) = (t (a i) ^^ t (b i)) := by
  induction k with
  | zero => exact ⟨.nil,fun t i => Fin.elim0 i⟩
  | succ k ih =>
    obtain ⟨p,h⟩ := ih (a ∘ Fin.castSucc) (b ∘ Fin.castSucc)
    let q := Op.xor ((a (Fin.last k)).castAdd k) ((b (Fin.last k)).castAdd k)
    refine ⟨p.snoc q,fun t i => ?_⟩
    cases i using Fin.lastCases with
    | last =>
      change (p.snoc q).values t (Fin.last (n+k)) = _
      simp only [Program.values_new,q,Op.read,old]
    | cast i => exact (Program.values_old p q t (Fin.natAdd n i)).trans (h t i)

def overlay (y z : α → Bits k) (a : α) : Bits k := fun i => y a i ^^ z a i

theorem merge (width : k ≤ u) (A : CanWrite u v x y) (B : CanWrite u w x z) :
    CanWrite u (v+w+1) x (overlay y z) := by
  obtain ⟨p,h⟩ := addBits (Fin.castAdd k) (Fin.natAdd k) (k := k)
  refine (A.append B).follow ⟨⟨k,p,Fin.natAdd _⟩,by simpa using width,fun a => ?_⟩
  funext i
  exact (h _ i).trans (by simp only [overlay,Fin.append_left,Fin.append_right])

theorem limit (A : CanWrite u v x y) (h : v*u ≤ w) : CanWrite w 1 x y := by
  obtain ⟨p,size,ok⟩ := A
  exact ⟨p,size.trans (by simpa using h),ok⟩

end Fourier.Staircase.Sweep.Mobile.MeetingEdge.CanWrite
