import Fourier.StaircaseMeetingPorts
import Fourier.StaircaseActiveLayer

/-!
# Local Boolean programs for the moving shelf

A single program must work on the whole family of labels at this
public address. A bound on the cost of one generic array operation
also pays for the canonical sorted-list update on one strip.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Port.Join Exchange.OpenRun.Padding.Active

variable {α : Type} {n k l u v w cap d : ℕ}
    {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}

/-- Uniform Boolean cost, in batches of size u. -/
def CanWrite (u v : ℕ) (x : α → Bits n) (y : α → Bits k) : Prop :=
  ∃ j : Boolean.Job n k, j.size ≤ v*u ∧ ∀ a, answer j (x a) = y a

namespace CanWrite

theorem ofTask (A : Task u x y) (le : A.price ≤ v) : CanWrite u v x y := by
  obtain ⟨j,b,h⟩ := A.bound
  exact ⟨j,b.trans (Nat.mul_le_mul_right u le),h⟩

theorem weaken (a : CanWrite u v x y) (h : v ≤ w) : CanWrite u w x y :=
  ofTask (Task.fixed v a) h

theorem append (a : CanWrite u v x y) (b : CanWrite u w x z) :
    CanWrite u (v+w) x (fun i => Fin.append (y i) (z i)) :=
  ((Task.fixed v a).append (Task.fixed w b)).bound

theorem follow (a : CanWrite u v x y) (b : CanWrite u w y z) : CanWrite u (v+w) x z :=
  ((Task.fixed v a).follow (Task.fixed w b)).bound

theorem wires (B : Library cap d u) (p : 0 < n) (h : Wires x y) : CanWrite u 1 x y :=
  ((Task.identity u x).rewire B p y h).bound

theorem eq (a : CanWrite u v x y) {g : α → Bits k} (h : ∀ i, y i = g i) :
    CanWrite u v x g := ((Task.fixed v a).map g h).bound

theorem select (a : CanWrite u v x y) (f : Fin l → Fin k) :
    CanWrite u v x (fun z => y z ∘ f) := ((Task.fixed v a).select f).bound

theorem read (r : Reads x y) : CanWrite u 0 x y := by
  choose f hf using r
  exact ((Task.identity u x).select f |>.map _ (fun a => funext fun i => hf i a)).bound

theorem fst (a : CanWrite u v x (fun i => Fin.append (y i) (z i))) : CanWrite u v x y :=
  (a.select (Fin.castAdd _)).eq (fun i => funext (Fin.append_left (y i) (z i)))

theorem snd (a : CanWrite u v x (fun i => Fin.append (y i) (z i))) : CanWrite u v x z :=
  (a.select (Fin.natAdd _)).eq (fun i => funext (Fin.append_right (y i) (z i)))

theorem refl : CanWrite u 0 x x := (Task.identity u x).bound

end CanWrite

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
