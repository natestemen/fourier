import Fourier.StaircaseProfileChain

/-!
# The two public lanes of a band pair

The column tape is written first, then the row tape. Reversing this
order at the incoming endpoint agrees with the packing order.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Young Young.StripSeed Strip Contents

variable {N p t b q n : ℕ} (W : Tile n) (A : W.Shapes) (d : Orientation)
    (fit : n ≤ b) (c : Bool)
def startAt (b : ℕ) (c : Bool) := if c then b else 0
def offset (i : ℕ) := Reading.offset (sign d c) (A c).val i

include fit in
theorem within (i : ℕ) : offset W A d c i + W.reserved A d c i ≤ b :=
  (Reading.fits _ _ _).trans ((Nat.le_add_left _ _).trans ((W.side c).fit.trans fit))

theorem nextLine {i j : ℕ} (hi : i < j) :
    offset W A d c i + W.reserved A d c i ≤ offset W A d c j :=
  (Reading.offset_next _ _ i).symm.trans_le (line_mono _ _ hi)

theorem volume : (∑ i ∈ Finset.range (W.runs A d c), W.reserved A d c i) = (W.side c).size := by
  have e (m : ℕ) : (∑ i ∈ Finset.range m, W.reserved A d c i) = offset W A d c m := by
    induction m with
    | zero => simp [offset,Reading.offset]
    | succ m ih => rw [Finset.sum_range_succ,ih];exact (Reading.offset_next _ _ _).symm
  exact (e _).trans (line_end _ _)

def lane : Slots (W.runs A d c) (2*b) (W.reserved A d c) where
  part i _ := {
    toFun := fun u => ⟨startAt b c + offset W A d c i + u.val,by
      have := within W A d fit c i
      have : startAt b c ≤ b := by rw [startAt];split <;> omega
      omega⟩
    inj' := fun _ _ e => Fin.ext (Nat.add_left_cancel (congrArg Fin.val e)) }
  disjoint i j _ _ lt u v e := by
    have a := congrArg Fin.val e
    simp only [Function.Embedding.coeFn_mk] at a
    have f := nextLine W A d c lt
    omega

theorem separate (i j : ℕ) (hi : _) (hj : _) (u : _) (v : _) :
    (lane W A d fit true).part i hi u ≠ (lane W A d fit false).part j hj v := by
  intro e
  have a := congrArg Fin.val e
  simp only [lane,Function.Embedding.coeFn_mk,startAt,if_true,Bool.false_eq_true,if_false] at a
  have f := within W A d fit false j
  omega

structure Layers (W : Tile n) (A : W.Shapes) (d : Orientation) (N p t b q : ℕ) where
  col : Trays N p t b q (2*b) (W.runs A d true)
  row : Trays N p t b q (2*b) (W.runs A d false)

namespace Layers
variable {W A d} (D : Layers W A d N p t b q) (K : Routine)

def both :=
  (D.col.chain K (lane W A d fit true)).thenDo (D.row.chain K (lane W A d fit false))

def Priced (k : ℕ) :=
  D.col.Priced (W.reserved A d true) k ∧ D.row.Priced (W.reserved A d false) k

theorem cost {k : ℕ} (ok : D.Priced k) :
    (D.both fit K).gates.length ≤ (W.meeting A d).letters *
      (k + Step.cost (allocation N p t b) K) := by
  rw [both,Pulse.length_then]
  refine (Nat.add_le_add (D.col.chain_cost K _ ok.1) (D.row.chain_cost K _ ok.2)).trans_eq ?_
  rw [← Nat.add_mul,volume,volume,Nat.add_comm]
  rfl

theorem error :
    (D.both fit K).err = ((W.meeting A d).letters:ℝ) * tol (allocation N p t b).r := by
  rw [both,Pulse.err_then,Trays.chain_error,Trays.chain_error,volume,volume,
    ← add_mul,← Nat.cast_add,Nat.add_comm]
  rfl

end Layers
end Fourier.Staircase.Profile
