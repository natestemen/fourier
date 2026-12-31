import Fourier.StaircaseActiveChild

/-!
# Concrete wire permutation for the two active lengths

The counter tape and answers occupy a contiguous interval after the
original lengths. Addresses in the initial segment are unchanged.
The processor scratch and the bank records move by the interval width.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Port

variable {m n d c q w t v : ℕ}

def split (n m c d : ℕ) := n + (2*c+(vertexSize m+(2+(d+1))))

def inset (n m c d q w t v : ℕ) :
    Fin (Prefix.full m n c q (d+1) w+t+v) ↪ Fin (Prefix.full m n c q (d+t+v+1) w) where
  toFun j :=
    let a := split n m c d
    let b := Prefix.full m n c q (d+1) w
    ⟨if j.val < a then j.val else if j.val < b then j.val+t+v else a+(j.val-b), by
      have := j.isLt
      simp only [a,b,split,Prefix.full,Prefix.size] at this ⊢
      split_ifs <;> omega⟩
  inj' := by
    intro i j e
    have h := congrArg Fin.val e
    dsimp only [split,Prefix.full,Prefix.size] at h
    apply Fin.ext
    split_ifs at h <;> omega

theorem inset_header (j : Fin d) :
    inset n m c d q w t v (((position m n c q d w j).castAdd t).castAdd v) =
      position m n c q (d+t+v) w ((j.castAdd t).castAdd v) := by
  apply Fin.ext
  simp only [inset,Function.Embedding.coeFn_mk,position,Prefix.toHeader,Fin.val_succ,
    Fin.val_castAdd,Fin.val_natAdd,split]
  split_ifs <;> omega

theorem inset_wires (h : 2 ≤ w) (j : Fin (Pending.size (c*q))) :
    inset n m c d q w t v (((TapeOrder.wires m n c q (d+1) h j).castAdd t).castAdd v) =
      TapeOrder.wires m n c q (d+t+v+1) h j := by
  have hi := (TapeOrder.wires m n c q (d+1) h j).isLt
  apply Fin.ext
  cases j using Fin.addCases <;>
    simp only [inset,Function.Embedding.coeFn_mk,TapeOrder.wires,Fin.append_left,
      Fin.append_right,TapeOrder.table,Mux.scratchLines,Prefix.aux,Prefix.toHeader,
      Fin.val_natAdd,Fin.val_castLE,Fin.val_castAdd,split] at hi ⊢ <;>
    simp only [Prefix.full,Prefix.size] at hi ⊢ <;>
    split_ifs <;> omega

theorem inset_tape (j : Fin t) :
    inset n m c d q w t v ((Fin.natAdd (Prefix.full m n c q (d+1) w) j).castAdd v) =
      position m n c q (d+t+v) w ((Fin.natAdd d j).castAdd v) := by
  apply Fin.ext
  simp only [inset,Function.Embedding.coeFn_mk,position,Prefix.toHeader,Fin.val_succ,
    Fin.val_castAdd,Fin.val_natAdd,split]
  simp only [Prefix.full,Prefix.size]
  split_ifs <;> omega

theorem inset_result (j : Fin v) :
    inset n m c d q w t v (Fin.natAdd (Prefix.full m n c q (d+1) w+t) j) =
      position m n c q (d+t+v) w (Fin.natAdd (d+t) j) := by
  apply Fin.ext
  simp only [inset,Function.Embedding.coeFn_mk,position,Prefix.toHeader,Fin.val_succ,
    Fin.val_castAdd,Fin.val_natAdd,split]
  simp only [Prefix.full,Prefix.size]
  split_ifs <;> omega

def assignment (N p b m d u : ℕ) : LayoutAt N p b m d u :=
  inset (Lists.count N p ((N+1)^4) m) m (Exchange.slots b m)
    (d+(digits N+digits N)) (Primary.steps b m) (scratch N p ((N+1)^4) m u)
    (Counter.tape (bits b m) (digits N)) (digits N+digits N)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
