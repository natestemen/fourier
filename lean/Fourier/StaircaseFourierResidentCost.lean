import Fourier.StaircaseFourierResidentRun

/-!
# Cost of the actual gate list with stationary work wires

The price of the processor instructions is read from any one legal
list, including masked operations. Processor width is independent of
the record capacity and adds no term to the reversible routing cost.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}
variable {s D C h : ℕ}
variable {e : ℕ} {x : Bits n} {es : List (Event m r)}
  {ts : List (Batch n m r D C s k)}

theorem resources (U : Instruction r w) (cap : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (hd : height s k + 1 ≤ D) (cnt : ts.length = groups s k e)
    (law : Legal x ts es) (φ : Equiv.Perm (Fin m)) :
    (emit U cap hk hs ts).length ≤
      (direct U φ es).length + 2*(s+e*k)*((180*C+50000)*D^5) := by
  have seq := account ts
  rw [cnt] at seq
  have h := (Sequence.resources (A := 180*C+50000) (B := C+248) hk hs hd seq).1
  rw [length U cap hk hs law φ,Nat.add_comm]
  exact Nat.add_le_add_left h _

theorem control (t r w : ℕ) (x : Bits n) (φ : Equiv.Perm (Fin m)) (u : Bits (m*r+w))
    (i : Fin n) : code t r w x φ u ((i.castLE (by omega : n ≤ n+t+m*r)).castAdd w) = x i := by
  change fixed _ _ _ _ _ = _
  rw [fixed,Fin.append_left]
  exact Boolean.layout_input _ _ _

variable {ι : Type} (labels : ι ↪ Bits n) (φ : ι → Equiv.Perm (Fin m))

def address (t r w : ℕ) : (ι × Bits (m*r+w)) ↪ Bits (n+t+m*r+w) where
  toFun z := code t r w (labels z.1) (φ z.1) z.2
  inj' := by
    rintro ⟨i,u⟩ ⟨j,v⟩ h
    have ij : i = j := by
      apply labels.injective
      funext a
      exact (control t r w (labels i) (φ i) u a).symm.trans
        ((congrFun h _).trans (control t r w (labels j) (φ j) v a))
    subst j
    exact congrArg (Prod.mk i) ((code t r w (labels i) (φ i)).injective h)

structure Schedule (n m r w D C s k e : ℕ) where
  cap : k ≤ m
  nonempty : 0 < k
  fits : k ≤ s
  depth : height s k + 1 ≤ D
  ts : List (Batch n m r D C s k)
  count : ts.length = groups s k e
  instructions : Instruction r w

namespace Schedule
variable (S : Schedule n m r w D C s k e)
def program := emit S.instructions S.cap S.nonempty S.fits S.ts
def Valid (x : Bits n) (a : Equiv.Perm (Fin m)) (gs : Circuit (m*r+w)) :=
  ∃ es, Legal x S.ts es ∧ direct S.instructions a es = gs

theorem execute {x : Bits n} {a : Equiv.Perm (Fin m)} {gs : Circuit (m*r+w)}
    (h : S.Valid x a gs) (v : State (m*r+w)) :
    eval S.program (store (tape s D C) r w x a v) =
      store (tape s D C) r w x a (eval gs v) := by
  obtain ⟨es,law,rfl⟩ := h
  exact run S.instructions S.cap S.nonempty S.fits law a v

theorem gates {x : Bits n} {a : Equiv.Perm (Fin m)} {gs : Circuit (m*r+w)}
    (h : S.Valid x a gs) :
    S.program.length ≤ gs.length + 2*(s+e*k)*((180*C+50000)*D^5) := by
  obtain ⟨es,law,rfl⟩ := h
  exact resources _ S.cap S.nonempty S.fits S.depth S.count law a

end Schedule
end Fourier.Staircase.Routing.Resident
