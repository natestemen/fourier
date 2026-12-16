import Fourier.BooleanBanks

/-!
# Opening a Boolean tape and using it as a prefix of a larger circuit

All trailing wires are spectators for a prefix word. In particular
they may hold answers when the inverse prefix is called for cleanup.
-/

namespace Fourier.CliffordT.Boolean
open Reversible
variable {n k c r : ℕ}

def front (n c r : ℕ) : Fin n ↪ Fin (n+c+r) :=
  ⟨Fin.castLE (by omega),fun _ _ h => Fin.ext (congrArg (fun i : Fin (n+c+r) => i.val) h)⟩

theorem front_out (x z : Bits n) (y : Bits r) :
    SameOutside (front n c r) (layout c x y) (layout c z y) := by
  intro i hi
  have e : ¬i.val < n := fun h => hi ⟨⟨i,h⟩,Fin.ext rfl⟩
  simp [layout,e]

theorem front_in (x : Bits n) (y : Bits r) :
    layout c x y ∘ front n c r = x :=
  funext fun i => layout_input _ _ i

def onFront (c r : ℕ) (gs : Circuit n) := place (front n c r) gs

theorem onFront_size (gs : Circuit n) : (onFront c r gs).length = gs.length :=
  place_length _ _

theorem onFront_action {gs : Circuit n} {x z : Bits n}
    (col : eval gs (EuclideanSpace.basisFun _ ℂ x) = EuclideanSpace.basisFun _ ℂ z)
    (c : ℕ) (y : Bits r) :
    eval (onFront c r gs) (EuclideanSpace.basisFun _ ℂ (layout c x y)) =
      EuclideanSpace.basisFun _ ℂ (layout c z y) := by
  apply place_basis _ _ _ _ (front_out _ _ _)
  rw [front_in,front_in]
  exact col

theorem undo_action {gs : Circuit n} {x z : Bits n}
    (col : eval gs (EuclideanSpace.basisFun _ ℂ x) = EuclideanSpace.basisFun _ ℂ z) :
    eval (reverse gs) (EuclideanSpace.basisFun _ ℂ z) = EuclideanSpace.basisFun _ ℂ x := by
  rw [eval_reverse,←col]
  exact (eval gs).symm_apply_apply _

def cleanTape (k : ℕ) (x : Bits n) : Bits (n+k) := layout k x (fun _ : Fin 0 => false)

namespace Program
variable (P : Program n k)

def openWord : Circuit (n+k) := lower (P.compute le_rfl)

theorem open_size : P.openWord.length ≤ 15*k := by
  rw [openWord,←bill_eq_length,compute_bill]
  exact P.cost_le

theorem open_action (x : Bits n) :
    eval P.openWord (EuclideanSpace.basisFun _ ℂ (cleanTape k x)) =
      EuclideanSpace.basisFun _ ℂ (P.values x) := by
  have t := (P.compute_correct le_rfl x (cleanTape k x)
    (fun j => layout_input x (fun _ : Fin 0 => false) j)
    (fun i lo hi => layout_zero (c := k) x (fun _ : Fin 0 => false) i lo hi)).1
  rw [openWord,eval_lower_basis,show execute (P.compute le_rfl) (cleanTape k x) =
    P.values x from funext t]

end Program
end Fourier.CliffordT.Boolean
