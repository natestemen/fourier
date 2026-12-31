import Fourier.BenesCount
import Fourier.StaircaseDirectLeaf

/-!
# A public tape for the permutation and gather recursions

There is one control wire per primitive of the ideal Beneš program.
An exchange uses a true bit. In particular any extra adjacent switches
used to implement a small exchange can all read the same bit. The tape
can be prepared before touching the tableau.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank

variable {N r b a : ℕ}

def setting : Benes.Gate N → Bool
  | .adjacent s => s.enabled
  | .panel .. => true

def settings : Benes.Program N → List Bool
  | .empty => []
  | .gate g => [setting g]
  | .seq p q => settings p ++ settings q
  | .call _ p => settings p

theorem size (p : Benes.Program N) : (settings p).length = p.primitives := by
  induction p <;> simp_all [settings,Benes.Program.primitives]

def Loaded (u : Bits r) (ref : ℕ → Fin r) (ls : List Bool) : Prop :=
  ∀ j, j < ls.length → ls[j]? = some (u (ref j))

theorem Loaded.split {u : Bits r} {ref : ℕ → Fin r} {p q : Benes.Program N}
    (h : Loaded u ref (settings (.seq p q))) :
    Loaded u ref (settings p) ∧ Loaded u (fun i => ref (p.primitives+i)) (settings q) := by
  simp only [settings, Loaded, List.length_append] at h
  constructor
  · intro j hj
    rw [← List.getElem?_append_left (l₂ := settings q) hj]
    exact h _ (by omega)
  intro j hj
  have e := h ((settings p).length+j) (by omega)
  rw [List.getElem?_append_right (by omega),Nat.add_sub_cancel_left,size] at e
  exact e

theorem Loaded.gate {u : Bits r} {ref : ℕ → Fin r} {g : Benes.Gate N}
    (h : Loaded u ref (settings (.gate g))) :
    u (ref 0) = setting g :=
  (Option.some.inj (h 0 (by simp [settings]))).symm

theorem product_rev (ls : List (Link r N)) (u : Bits r) :
    product ls.reverse u = (product ls u)⁻¹ := by
  induction ls with
  | nil => simp [product]
  | cons k ks ih =>
    rw [List.reverse_cons,product_append,ih,product,product,one_mul,product,mul_inv_rev]
    simp only [Link.perm]
    split <;> simp

def links (c : Fin r) : Benes.Gate N → List (Link r N)
  | .adjacent s => [⟨c,s.a,s.b,s.adj⟩]
  | .panel d x y h back =>
    let ls := direct c d x y h
    if back then ls.reverse else ls

theorem links_eq (c : Fin r) (u : Bits r) (g : Benes.Gate N) (h : u c = setting g) :
    product (links c g) u = g.perm := by
  cases g with
  | adjacent s =>
    simp only [setting] at h
    simp [links, product, Link.perm, h, Benes.Gate.perm, Benes.Switch.perm]
  | panel d x y fit back =>
    simp only [setting] at h
    cases back <;> simp [links,product_rev,direct_eq,h,Benes.Gate.perm]

/-- Emit the entire subtree as a single switch bank when the caller's
width is bounded. The positions depend only on the cleared program. -/
def flatten (ref : ℕ → Fin r) : Benes.Program N → List (Link r N)
  | .empty => []
  | .gate g => links (ref 0) g
  | .seq p q => flatten ref p ++ flatten (fun i => ref (p.primitives+i)) q
  | .call _ p => flatten ref p

theorem flatten_eq (u : Bits r) (ref : ℕ → Fin r) (p : Benes.Program N)
    (h : Loaded u ref (settings p)) :
    product (flatten ref p) u = p.perm := by
  induction p generalizing ref with
  | empty => rfl
  | gate g => exact links_eq _ _ _ h.gate
  | seq p q hs ht =>
    rw [flatten,product_append,hs _ h.split.1,ht _ h.split.2]; rfl
  | call _ _ ih => exact ih _ h

theorem clear_size (p : Benes.Program N) : p.clear.primitives = p.primitives := by
  induction p <;> simp_all [Benes.Program.clear,Benes.Program.primitives]

theorem flatten_clear (ref : ℕ → Fin r) (p : Benes.Program N) :
    flatten ref p.clear = flatten ref p := by
  induction p generalizing ref with
  | empty => rfl
  | gate g => cases g <;> rfl
  | seq p q hs ht => rw [Benes.Program.clear,flatten,flatten,clear_size,hs,ht]
  | call _ _ ih => exact ih _

end Fourier.Staircase.Bisection
