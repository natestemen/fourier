import Fourier.StaircaseActiveBank

/-!
# In-place pending instruction

Use the idle Boolean scratch for the two check bits. No copy of the
matching table, address layout or frontier is made between the walks.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT RectangleSchedule RectangleSchedule.Geometry Prefix

namespace TapeOrder
variable {m n c q d w : ℕ}

def table (m n c q d w : ℕ) (i : Fin (c*q+c*q)) : Fin (full m n c q d w) :=
  Fin.natAdd n (Fin.natAdd (size m c d w) ((keys c q i).castAdd _))

def wires (m n c q d : ℕ) (room : 2 ≤ w) :
    Fin (Pending.size (c*q)) ↪ Fin (full m n c q d w) where
  toFun := Fin.append (table m n c q d w) (Mux.scratchLines room)
  inj' := by
    intro i j h
    have disjoint (i j) : table m n c q d w i ≠ Mux.scratchLines
        (m := m) (n := n) (c := c) (q := q) (d := d) room j := by
      intro eq
      have v := congrArg Fin.val eq
      simp only [table,Mux.scratchLines,Function.Embedding.coeFn_mk,Prefix.aux,Prefix.toHeader,
        Fin.val_natAdd,Fin.val_castAdd,Fin.val_castLE,size] at v
      omega
    cases i using Fin.addCases <;> cases j using Fin.addCases <;>
      simp only [Fin.append_left,Fin.append_right] at h
    · apply congrArg
      apply (keys c q).injective
      apply Fin.ext
      have v := congrArg Fin.val h
      simp only [table,Fin.val_natAdd,Fin.val_castAdd] at v
      omega
    · exact (disjoint _ _ h).elim
    · exact (disjoint _ _ h.symm).elim
    · exact congrArg _ ((Mux.scratchLines room).injective h)

theorem used (room : 2 ≤ w) (B : Banks c) (e : Bits (vertexSize m)) (z : Bits d)
    (y : Bits n) (v : Bits (spineSize m c q)) {l : List Cell} (T : BitTable l) :
    Prefix.raw B e z y (Fin.append (pending B q (Array.order c q) T) v) w ∘
      wires m n c q d room =
      Pending.pack (Pending.bank c q 0 B.low T) (Pending.bank c q B.low B.high T) := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    simp only [Function.comp_apply,wires,Function.Embedding.coeFn_mk,Fin.append_left,
      Pending.pack,Prefix.raw,string,table,Fin.append_right]
    exact congrFun (decode B T) i
  | right i =>
    simp only [Function.comp_apply,wires,Function.Embedding.coeFn_mk,Pending.pack,
      Fin.append_right,Mux.scratchLines]
    exact Prefix.scratch _ _ _ _ _ _

end TapeOrder

namespace Rect
open Port
variable {m N p r u d c q : ℕ} {ι : Type}

theorem two : 2 ≤ scratch N p r m u := by
  unfold scratch scratchWidth
  omega

def wires (N p r m u d c q : ℕ) : Fin (Pending.size (c*q)) ↪ Fin (total N p r m u d c q) :=
  TapeOrder.wires m (Lists.count N p r m) c q (d+1) two

def sign (N p r m u d c q : ℕ) := CliffordT.place (wires N p r m u d c q) (Pending.word c q)

theorem sign_cost :
    (sign N p r m u d c q).length = q*(7*c+5) := by
  rw [sign,place_length,Pending.word_cost]

theorem retained (z : ι ↪ Bits d) (P : ι → Panel m c q) (i : ι) (j : (P i).beginAt.Key) :
    first N p r u z P i j ∘ wires N p r m u d c q =
      Pending.pack (Pending.bank c q 0 (P i).lo j.bits) (Pending.bank c q (P i).lo (P i).hi j.bits) :=
  TapeOrder.used two (banks (P i)) (shape m (P i).geom.right) (tagged z P i)
    (fun _ : Fin (Lists.count N p r m) => false)
    (spine m c q (j.shape ∘ address (banks (P i)) (initial (2*c) q))) j.bits

end Rect
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
