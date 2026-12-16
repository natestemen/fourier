import Fourier.RibbonSlice

/-!
# Composition of physical ribbon gates

The scheduled list fixes the run order and every offset. The
hypothesis on a gate refers to the ideal prefix. An induction on the
list shows that these are also the actual inputs to the exterior gates.
-/

noncomputable section
namespace Fourier.DiagramWindow.Ribbon
open Contents Young Secondary Strip Carrier.Circuit

theorem fold_eq {X I : Type} (f g : X → I → X) (z : X) (xs : List I)
    (ok : ∀ p i q, xs = p ++ i :: q → f (p.foldl g z) i = g (p.foldl g z) i) :
    xs.foldl f z = xs.foldl g z := by
  induction xs generalizing z with
  | nil => rfl
  | cons i xs ih =>
    rw [List.foldl_cons,List.foldl_cons,show f z i = g z i from ok [] i xs rfl]
    exact ih _ fun p j q e => ok (i :: p) j q (by rw [List.cons_append,e])

variable {N : ℕ} (B : Shape N) (w : Slot → ℕ) (a : ℕ) (s : Bool → Orientation)

def gate (z : Tableau B → ℂ) (m : Move) :=
  let l := a+width w m.pre
  if fit : l+(w m.x+w m.y) ≤ N then circuit l (w m.x) (w m.y) fit B (s m.x.side) z else z

theorem gate_exact (z : Tableau B → ℂ) (m : Move) (ne : s m.x.side ≠ s m.y.side)
    (first : SignedAt (young B) (a+width w m.pre) (w m.x) (s m.x.side) z)
    (second : SignedAt (young B) (a+width w m.pre+w m.x) (w m.y) (s m.y.side) z) :
    gate B w a s z m = young B (m.run N w a).perm z := by
  have fit := second.choose
  rw [Nat.add_assoc _ (w m.x)] at fit
  rw [gate,Move.run,dif_pos fit,dif_pos fit,Benes.Program.perm,Benes.Gate.perm,if_neg (by decide)]
  exact circuit_exact fit ne first second

def sequence (ms : List Move) (z : Tableau B → ℂ) := ms.foldl (gate B w a s) z

def nominal (z : Tableau B → ℂ) (m : Move) := young B (m.run N w a).perm z

theorem nominal_eq (ms : List Move) (z : Tableau B → ℂ) :
    ms.foldl (nominal B w a) z = young B (run N w a ms).perm z := by
  induction ms generalizing z with
  | nil => exact ((young_law B).one _).symm
  | cons m ms ih =>
    rw [List.foldl_cons,ih,nominal,run,Benes.Program.perm,(young_law B).mul]

theorem sequence_exact (ms : List Move) (z : Tableau B → ℂ)
    (ready : ∀ before pre i j after, ms = before ++ ⟨pre,i,j⟩ :: after →
      let l := a+width w pre
      let v := young B (run N w a before).perm z
      s i.side ≠ s j.side ∧ SignedAt (young B) l (w i) (s i.side) v ∧
        SignedAt (young B) (l+w i) (w j) (s j.side) v) :
    sequence B w a s ms z = young B (run N w a ms).perm z := by
  rw [sequence,← nominal_eq]
  apply fold_eq
  rintro p ⟨pre,i,j⟩ q eq
  rw [nominal_eq]
  obtain ⟨ne,hx,hy⟩ := ready _ _ _ _ _ eq
  exact gate_exact B w a s _ _ ne hx hy

end Fourier.DiagramWindow.Ribbon
