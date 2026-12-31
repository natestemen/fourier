import Fourier.StaircaseActiveCounter

/-!
# The reduced-width controls in the public register

The bank readout occupies the two pending banks in physical order.
The two original widths are retained in the control tag. These
references have no overlap with the check bits or with either bank.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Port RectangleSchedule RectangleSchedule.Geometry

variable {ι : Type} {m c q d n N p r u w : ℕ}

def labels (w : ℕ) (z : ι ↪ Bits d) (T : ι → Tie m c q) : ι ↪ Bits (d+(w+w)) where
  toFun i := Fin.append (z i) (Counter.label w ((T i).original false) ((T i).original true))
  inj' := by
    intro i j e
    apply z.injective
    funext k
    simpa only [Fin.append_left] using congrFun e (k.castAdd (w+w))

def position (m n c q d w : ℕ) (i : Fin d) : Fin (Prefix.full m n c q (d+1) w) :=
  Prefix.toHeader m n c q (d+1) w (Fin.natAdd (2*c) (Fin.natAdd (vertexSize m)
    (Fin.natAdd 2 (i.succ.castAdd w))))

theorem apart (room : 2 ≤ w) (i : Fin d) :
    ¬ ∃ j, TapeOrder.wires m n c q (d+1) room j = position m n c q d w i := by
  rintro ⟨j,e⟩
  cases j using Fin.addCases with
  | left j =>
    have h := congrArg Fin.val e
    simp only [TapeOrder.wires,Function.Embedding.coeFn_mk,Fin.append_left,
      TapeOrder.table,position,Prefix.toHeader,Prefix.size,Fin.val_natAdd,Fin.val_castAdd,
      Fin.val_succ] at h
    omega
  | right j =>
    have h := congrArg Fin.val e
    simp only [TapeOrder.wires,Function.Embedding.coeFn_mk,Fin.append_right,
      Mux.scratchLines,position,Prefix.aux,Prefix.toHeader,Fin.val_natAdd,Fin.val_castAdd,
      Fin.val_castLE,Fin.val_succ] at h
    omega

def header (N p r m u d c q : ℕ) :=
  position m (Lists.count N p r m) c q d (scratch N p r m u)

theorem visible (z : ι ↪ Bits d) (P : ι → Panel m c q) (i : ι) (x : (P i).beginAt.Key) :
    Padding.start n (banks (P i)) q m (initial (2*c) q) (Array.order c q)
      (Prefix.inject (tagged z P) P w i) x ∘ position m n c q d w = z i := by
  funext j
  simp only [Function.comp_apply,Padding.start,string,Prefix.inject,
    Function.Embedding.coeFn_mk,Prefix.pack,tagged,position,Prefix.toHeader,
    Fin.append_left,Fin.append_right,Fin.cons_succ]

theorem observe (z : ι ↪ Bits d) (P : ι → Panel m c q) (i : ι) (x : (P i).beginAt.Key) :
    first N p r u z P i x ∘ header N p r m u d c q = z i := by
  exact visible (n := Lists.count N p r m) (w := scratch N p r m u) z P i x

abbrev total (N p r m u d c q w : ℕ) := Rect.total N p r m u (d+(w+w)) c q

def counter (N p r m u d c q w : ℕ) : Counter (total N p r m u d c q w) (c*q) w where
  zero := wires N p r m u (d+(w+w)) c q (Pending.checkBit (c*q) false)
  start b i := header N p r m u (d+(w+w)) c q
    (Fin.natAdd d (if b then Fin.natAdd w i else i.castAdd w))
  hits b i := wires N p r m u (d+(w+w)) c q (Pending.entry b i)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
