import Fourier.StaircaseStripBoxLookup
import Fourier.StaircaseOrder

/-!
# Restoring the row and column order under quantum control

In the vertical orientation the lookup works in the transposed Young
diagram. A single controlled exchange restores the untransposed box.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box
open CliffordT CliffordT.Reversible CliffordT.Boolean CliffordT.Rotation Switch Strip Contents

def rails (d : ℕ) : Rails (d+d) d where
  left := ⟨Fin.castAdd d,Fin.castAdd_injective _ _⟩
  right := ⟨Fin.natAdd d,Fin.natAdd_injective _ _⟩
  apart := by
    intro i j h
    have e := congrArg Fin.val h
    change i.val = d+j.val at e
    omega

theorem exchanged (d r c : ℕ) : (rails d).Exchanged (pair d r c) (pair d c r) := by
  constructor
  · intro i; simp only [rails,Function.Embedding.coeFn_mk,pair,Fin.append_left,Fin.append_right]
  · intro i; simp only [rails,Function.Embedding.coeFn_mk,pair,Fin.append_left,Fin.append_right]
  · intro i l r
    cases i using Fin.addCases with
    | left i => exact (l i rfl).elim
    | right i => exact (r i rfl).elim

variable {n d k : ℕ} (c : Fin n)

def mount (k d : ℕ) : Fin ((d+d)+1) ↪ Fin (n+k+(d+d)) where
  toFun := Fin.snoc (α := fun _ => Fin (n+k+(d+d))) (Fin.natAdd (n+k))
    ((c.castAdd k).castAdd (d+d))
  inj' := by
    intro i j h
    cases i using Fin.lastCases <;> cases j using Fin.lastCases <;>
      simp only [Fin.snoc_last,Fin.snoc_castSucc,Fin.ext_iff,Fin.val_castAdd,Fin.val_natAdd,
        Fin.val_castSucc,Fin.val_last] at h ⊢ <;> omega

theorem mounted (x : Bits n) (p : Bits (d+d)) :
    layout k x p ∘ mount c k d = join (fresh 0 p) (fun _ => x c) := by
  funext i
  cases i using Fin.lastCases with
  | last => simp only [Function.comp_apply,mount,Function.Embedding.coeFn_mk,Fin.snoc_last,first]; exact (join_last (fresh 0 p) (fun _ => x c)).symm
  | cast i =>
    simp only [Function.comp_apply,mount,Function.Embedding.coeFn_mk,Fin.snoc_castSucc,last,join_old]
    simp [fresh]

def turn (k d : ℕ) := place (mount c k d) (lower ((rails d).swap 0))

theorem turn_cost (k d : ℕ) : (turn c k d).length = 17*d := by
  rw [turn,place_length,← bill_eq_length,Rails.cost]

theorem turn_at (x : Bits n) (s : Orientation) (q : Cell) (flag : x c = Sign.vertical s) :
    eval (turn c k d) (EuclideanSpace.basisFun _ ℂ (layout k x
      (pair d (swap s q).1 (swap s q).2))) =
    EuclideanSpace.basisFun _ ℂ (layout k x (pair d q.1 q.2)) := by
  apply place_basis
  · intro i hi
    cases i using Fin.addCases with
    | left i => exact layout_below x _ _ _ i.isLt
    | right i =>
      apply (hi ⟨i.castSucc,?_⟩).elim
      simp only [mount,Function.Embedding.coeFn_mk,Fin.snoc_castSucc]
  · rw [mounted,mounted,eval_lower_basis,Rails.execute_swap _ (exchanged _ _ _),flag]
    cases s <;> rfl

end Fourier.Staircase.Peel.Box
