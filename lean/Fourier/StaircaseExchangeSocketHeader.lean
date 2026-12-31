import Fourier.StaircaseExchangeSocket

/-!
# Separation of the physical inputs at an open crossing

The enable and constants live in the read-only part of the
header. Scratch lines occupy its final contiguous region. The
forward output precedes this entire interval. The reverse output
follows the interval.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
open CliffordT Staircase.Cauchy

variable (m n c q d w : ℕ) (s : Array.Slot) (hs : s ∈ Array.order c q)

abbrev firstTarget := Control.front n (size m c d w + file m c q)

abbrev lastTarget (hs : s ∈ Array.order c q) :=
  (index s hs).target m n (size m c d w)

def Inside (i : Fin (full m n c q d w)) :=
  n ≤ i.val ∧ i.val < n + size m c d w

def Literal (i : Fin (full m n c q d w)) :=
  Inside m n c q d w i ∧ ∀ j, i ≠ aux m n c q d w j

theorem aux_in (j) : Inside m n c q d w (aux m n c q d w j) := by
  simp only [Inside,aux,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
  omega

theorem enable_in (hs : s ∈ Array.order c q) :
    Literal m n c q d w (enable m n c q d w s hs) := by
  unfold enable
  generalize (⟨_,_⟩ : Fin (2*c)) = i
  constructor
  · simp only [Inside,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
    omega
  · intro j h
    have e := congrArg Fin.val h
    simp only [aux,toHeader,Fin.val_natAdd,Fin.val_castAdd] at e
    omega

theorem constant_in (b) : Literal m n c q d w (constant m n c q d w b) := by
  unfold constant
  generalize (⟨_,_⟩ : Fin 2) = i
  constructor
  · simp only [Inside,toHeader,Fin.val_natAdd,Fin.val_castAdd,size]
    omega
  · intro j h
    have e := congrArg Fin.val h
    simp only [aux,toHeader,Fin.val_natAdd,Fin.val_castAdd] at e
    omega

variable {m n c q d w s} {i : Fin (full m n c q d w)}

theorem Inside.front (a : Inside m n c q d w i) (j : Fin n) : i ≠ firstTarget m n c q d w j := by
  intro h
  have e := congrArg Fin.val h
  change i.val = j.val at e
  have := a.1
  omega

theorem Inside.back (a : Inside m n c q d w i) (j : Fin (vertexSize m+1)) :
    i ≠ lastTarget m n c q d w s hs j := by
  intro h
  have e := congrArg Fin.val h
  change i.val = n + (size m c d w + _) at e
  have := a.2
  omega

theorem Literal.front (a : Literal m n c q d w i) :
    Mux.Free (firstTarget m n c q d w) i := ⟨a.1.front,a.2⟩

theorem Literal.back (a : Literal m n c q d w i) :
    Mux.Free (lastTarget m n c q d w s hs) i := ⟨a.1.back hs,a.2⟩

variable (m n c q d w s) (hs : s ∈ Array.order c q)

theorem frontLayout (blank : Bits n) :
    Mux.Layout (firstTarget m n c q d w) (enable m n c q d w s hs)
      (constant m n c q d w ∘ blank) :=
  ⟨(enable_in _ _ _ _ _ _ _ hs).front,fun j => (constant_in _ _ _ _ _ _ (blank j)).front,
    fun i => (aux_in _ _ _ _ _ _ i).front⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
