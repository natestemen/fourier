import Fourier.StaircaseFourierSocket

/-!
# Acting on the stationary processor and selected records

A gate touching both sets of wires is a single placed gate. The
proof uses the full vector on all processor wires, with no reset
assumption at intermediate nodes.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}

theorem commute {f : Fin m ↪ Fin q} {c : Bits m ↪ Bits q}
    (read : ∀ x, c x ∘ f = x) (same : ∀ x y, SameOutside f (c x) (c y))
    (g : Fin l ↪ Fin m) (U : Circuit l) (v : State m) :
    eval (place (g.trans f) U) (Code.encode c v) = Code.encode c (eval (place g U) v) := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr v]
  simp only [map_sum,map_smul]
  refine Finset.sum_congr rfl fun x _ => ?_
  rw [Code.basis]
  change _ • eval _ (ket _) = _ • Code.encode c (eval _ (ket _))
  have e : c x ∘ (g.trans f) = x ∘ g := congrArg (fun p => p ∘ g) (read x)
  rw [expand,expand,e,map_sum]
  congr 1
  refine Finset.sum_congr rfl fun y _ => ?_
  rw [map_smul,ket,Code.basis]
  have fill_eq : fill (g.trans f) (c x) y = c (fill g x y) := by
    funext j
    by_cases h : ∃ i, f i = j
    · obtain ⟨i,rfl⟩ := h
      rw [show c (fill g x y) (f i) = fill g x y i from congrFun (read _) i]
      by_cases h : ∃ k, g k = i
      · obtain ⟨k,rfl⟩ := h
        rw [← show (g.trans f) k = f (g k) from rfl,fill_apply,fill_apply]
      · rw [fill_outside _ _ _ _ (show ¬∃ k, (g.trans f) k = f i from
          fun ⟨k,a⟩ => h ⟨k,f.injective a⟩),fill_outside g _ _ _ h]
        exact congrFun (read _) i
    · rw [fill_outside _ _ _ _ (show ¬∃ k, (g.trans f) k = j from fun ⟨k,a⟩ => h ⟨g k,a⟩)]
      exact same _ _ _ h
  rw [fill_eq]

abbrev store (t r w : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) :=
  Code.encode (code t r w x φ)

theorem act (t : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) (a : Fin l ↪ Fin m)
    (U : Circuit (l*r+w)) (v : State (m*r+w)) :
    eval (place (pin (n+t) r w a) U) (store t r w x φ v) =
      store t r w x φ (eval (place (ports r w (a.trans φ.toEmbedding)) U) v) := by
  have eq : (a.trans φ.toEmbedding).trans φ.symm.toEmbedding = a := by ext i; simp
  have e := commute (f := pin (n+t) r w φ.symm.toEmbedding) (c := code t r w x φ)
    (restrict t x φ) (outside t x φ) (ports r w (a.trans φ.toEmbedding)) U v
  rw [pin_comp,eq] at e
  exact e

def extend (w : ℕ) (U : Circuit q) := place (Cauchy.Control.front q w) U

theorem lift_basis {U : Circuit q} {a b : Bits q} (eq : eval U (ket a) = ket b) (v : Bits w) :
    eval (extend w U) (ket (Fin.append a v)) = ket (Fin.append b v) := by
  have h := Cauchy.Control.place_run v U (ket a)
  rw [eq,Cauchy.Control.basis,Cauchy.Control.basis] at h
  exact h

theorem install {x y : Bits n} {φ ψ : Equiv.Perm (Fin m)}
    {U : Circuit (n+t+m*r)}
    (eq : ∀ v : Bits (m*r+w),
      eval U (ket (image m t x (records (r := r) (w := w) φ v))) =
        ket (image m t y (records (r := r) (w := w) ψ v))) (a : State (m*r+w)) :
    eval (extend w U) (store t r w x φ a) = store t r w y ψ a := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr a]
  simp only [map_sum,map_smul,store,Code.basis]
  refine Finset.sum_congr rfl fun i _ => ?_
  exact congrArg (_ • ·) (lift_basis (eq i) (device (m := m) (r := r) i))

end Fourier.Staircase.Routing.Resident
