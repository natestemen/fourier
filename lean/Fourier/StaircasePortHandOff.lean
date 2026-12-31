import Fourier.StaircaseCauchyMoveVertical

/-!
# Two canonical caches on one physical register

Each side consists of a diagram and its signed description of the
edge. The forward and backward calls use the same scratch. The second
call erases the previous diagram without erasing either edge record.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.HandOff
open CliffordT CliffordT.Boolean Exterior.Batch

variable {d r k : ℕ}

abbrev width (d r k : ℕ) := (d+r)+(d+r)+k

def addr (n k : ℕ) (b : Bool) (i : Fin n) : Fin (n+n+k) :=
  (if b then Fin.natAdd n i else i.castAdd n).castAdd k

def wires (d r k : ℕ) (b : Bool) : Fin (d+r+k+d) ↪ Fin (width d r k) where
  toFun := Fin.addCases (Fin.addCases (addr (d+r) k b) (Fin.natAdd (d+r+(d+r))))
    (fun i => addr (d+r) k (!b) (i.castAdd r))
  inj' := by
    intro i j h
    have e := congrArg Fin.val h
    apply Fin.ext
    cases i using Fin.addCases <;> cases j using Fin.addCases
    · rename_i i j
      cases i using Fin.addCases <;> cases j using Fin.addCases <;> cases b <;>
        simp only [addr,Fin.addCases_left,Fin.addCases_right,Bool.not_true,Bool.not_false,
          Bool.false_eq_true,if_false,if_true,Fin.val_castAdd,Fin.val_natAdd] at e ⊢ <;> omega
    · rename_i i j
      cases i using Fin.addCases <;> cases b <;> simp only [addr,Fin.addCases_left,
        Fin.addCases_right,Bool.not_true,
        Bool.not_false,
          Bool.false_eq_true,if_false,if_true,Fin.val_castAdd,Fin.val_natAdd] at e ⊢ <;> omega
    · rename_i i j
      cases j using Fin.addCases <;> cases b <;> simp only [addr,Fin.addCases_left,
        Fin.addCases_right,Bool.not_true,
        Bool.not_false,
          Bool.false_eq_true,if_false,if_true,Fin.val_castAdd,Fin.val_natAdd] at e ⊢ <;> omega
    · cases b <;> simp only [addr,Fin.addCases_right,Bool.not_true,Bool.not_false,
          Bool.false_eq_true,if_false,if_true,Fin.val_castAdd,Fin.val_natAdd] at e ⊢ <;> omega

def pair (k : ℕ) (x y : Bits (d+r)) : Bits (width d r k) :=
  Fin.append (Fin.append x y) (fun _ => false)

def bank (k : ℕ) (b : Bool) (x : Bits (d+r)) (y : Bits d) (p : Bits r) :=
  if b then pair (d := d) (r := r) k (Fin.append y p) x
  else pair (d := d) (r := r) k x (Fin.append y p)

theorem read (b : Bool) (x : Bits (d+r)) (y : Bits d) (p : Bits r) :
    bank k b x y p ∘ wires d r k b = layout k x y := by
  funext j
  cases j using Fin.addCases with
  | left j =>
    cases j using Fin.addCases with
    | left j => cases b <;> simp only [bank,pair,wires,addr,Function.comp_apply,Function.Embedding.coeFn_mk,Fin.addCases_left,
        Bool.not_true,
        Bool.not_false,Bool.false_eq_true,if_true,if_false,Fin.append_left,Fin.append_right] <;>
        simp [layout]
    | right j =>
      cases b <;> simp only [bank,pair,wires,addr,Function.comp_apply,Function.Embedding.coeFn_mk,Fin.addCases_left,
        Fin.addCases_right,Bool.not_true,
        Bool.not_false,Bool.false_eq_true,if_true,if_false,Fin.append_right] <;>
        simp [layout,show ¬ d+r+k ≤ d+r+j.val by omega]
  | right j =>
    cases b <;> simp only [bank,pair,wires,addr,Function.comp_apply,Function.Embedding.coeFn_mk,Fin.addCases_right,Bool.not_true,
        Bool.not_false,Bool.false_eq_true,if_true,if_false,Fin.append_left,Fin.append_right] <;>
        simp [layout,show ¬ d+r+k+j.val < d+r by omega]

theorem off (b : Bool) (x : Bits (d+r)) (y z : Bits d) (p : Bits r) :
    SameOutside (wires d r k b) (bank k b x y p) (bank k b x z p) := by
  intro j h
  change Fin (d+r+(d+r)+k) at j
  cases j using Fin.addCases with
  | right j => cases b <;> simp only [bank,pair,Bool.false_eq_true,if_false,if_true,Fin.append_right]
  | left j =>
    cases j using Fin.addCases with
    | left j =>
      cases b
      · simp only [bank,pair,Bool.false_eq_true,if_false,Fin.append_left]
      cases j using Fin.addCases with
      | left j => exact (h ⟨Fin.natAdd (d+r+k) j,by simp [wires,addr]⟩).elim
      | right j => simp only [bank,pair,if_true,Fin.append_left,Fin.append_right]
    | right j =>
      cases b
      · cases j using Fin.addCases with
        | left j => exact (h ⟨Fin.natAdd (d+r+k) j,by simp [wires,addr]⟩).elim
        | right j => simp only [bank,pair,Bool.false_eq_true,if_false,Fin.append_left,Fin.append_right]
      · simp only [bank,pair,if_true,Fin.append_left,Fin.append_right]

theorem apply_at (b : Bool) (G : Circuit (d+r+k+d)) (x : Bits (d+r)) (y z : Bits d) (p : Bits r)
    (h : eval G (ket (layout k x y)) = ket (layout k x z)) :
    eval (place (wires d r k b) G) (ket (bank k b x y p)) = ket (bank k b x z p) := by
  apply place_basis
  · exact off b x y z p
  · rw [read,read]
    exact h

end Fourier.Staircase.Port.HandOff
