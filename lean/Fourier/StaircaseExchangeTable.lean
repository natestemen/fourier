import Fourier.StaircaseExchangeTransfer
import Fourier.StaircaseExchangeCut

/-!
# Connecting padded wires to the pending table at the virtual cut

There are two fixed banks, each with c slots per column. The second
one starts at the same wire on every branch. Zero padding contributes
neither to the phase nor to the transported bits.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Pending
open CliffordT RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel

variable {r q c : ℕ} {l k : List RectangleSchedule.Cell}

def readBit (U : BitTable l) (a : RectangleSchedule.Cell) :=
  if h : a ∈ l then U ⟨a,h⟩ else false

theorem bitNat (U : BitTable l) (a : RectangleSchedule.Cell) :
    (readBit U a).toNat = booked U a := by
  rw [readBit,booked]
  split
  next h => cases U ⟨a,h⟩ <;> rfl
  · rfl

def bank (c q a n : ℕ) (U : BitTable l) : Bits (c*q) := fun i =>
  let p : Fin c × Fin q := finProdFinEquiv.symm i
  if p.1.val < n then readBit U (a+p.1.val,p.2.val) else false

theorem bank_at (U : BitTable l) (a n : ℕ) (i : Fin c) (j : Fin q) :
    (bank c q a n U (finProdFinEquiv (i,j))).toNat =
      if i.val < n then booked U (a+i.val,j.val) else 0 := by
  simp only [bank,Equiv.symm_apply_apply]
  split
  · exact bitNat U _
  · rfl

theorem bank_eq (U : BitTable l) (V : BitTable k) (a b : ℕ) {n : ℕ} (fit : n ≤ c) :
    bank c q a n U = bank c q b n V ↔
      ∀ i, i < n → ∀ j, j < q → booked U (a+i,j) = booked V (b+i,j) := by
  constructor
  · intro h i hi j hj
    have z := congrArg Bool.toNat (congrFun h (finProdFinEquiv (⟨i,hi.trans_le fit⟩,⟨j,hj⟩)))
    rwa [bank_at,bank_at,if_pos hi,if_pos hi] at z
  · intro h
    funext i
    obtain ⟨⟨i,j⟩,rfl⟩ := (finProdFinEquiv (m := c) (n := q)).surjective i
    have inj : Function.Injective Bool.toNat := by
      intro x y;cases x <;> cases y <;> simp
    apply inj
    rw [bank_at,bank_at]
    split
    next hi => exact h _ hi _ j.isLt
    · rfl

theorem column_tally (U : BitTable l) (a : ℕ) {n : ℕ} (fit : n ≤ c) (j : Fin q) :
    tally (bank c q a n U) (column c j) =
      ∑ i ∈ Finset.Ico a (a+n), booked U (i,j.val) := by
  rw [tally,column,List.map_ofFn,List.sum_ofFn,Finset.sum_Ico_eq_sum_range,
    Nat.add_sub_cancel_left]
  let f := fun i : ℕ => if i < n then booked U (a+i,j.val) else 0
  calc
    _ = ∑ i : Fin c, f i.val := Finset.sum_congr rfl fun i _ => bank_at U a n i j
    _ = ∑ i ∈ Finset.range n, f i := by
      rw [Fin.sum_univ_eq_sum_range]
      symm
      apply Finset.sum_subset (Finset.range_mono fit)
      intro i _ hi
      exact if_neg (mt Finset.mem_range.mpr hi)
    _ = _ := Finset.sum_congr rfl fun _ h => if_pos (Finset.mem_range.mp h)

def input (c q : ℕ) (Z : Plan r) (U : BitTable l) :=
  pack (bank c q 0 Z.b U) (bank c q Z.b (r-Z.b) U)

def moved (c q : ℕ) (Z : Plan r) (U : BitTable l) :=
  pack (bank c q Z.b (r-Z.b) U) (bank c q 0 Z.b U)

def output (c q : ℕ) (Z : Plan r) (V : BitTable k) :=
  pack (bank c q 0 (r-Z.b) V) (bank c q (r-Z.b) Z.b V)

variable (Z : Plan r) (U : BitTable l) (V : BitTable k)
    (first : Z.a = 0) (last : Z.c = r) (lcap : Z.b ≤ c) (rcap : r-Z.b ≤ c)

include first last lcap rcap in
theorem wire_order :
    moved c q Z U = output c q Z V ↔ Transit Z U V 0 q := by
  rw [moved,output,pack_inj,bank_eq U V _ _ rcap,bank_eq U V _ _ lcap]
  have inside := Z.bc.trans Z.fit
  constructor
  · rintro ⟨right,left⟩ j _ hj i
    rw [Plan.at_slot,first,if_neg (Nat.not_lt_zero _)]
    by_cases hi : i.val < Z.b
    · rw [if_pos hi,Plan.y,last,add_comm i.val]
      simpa using (left _ hi j hj).symm
    · rw [if_neg hi,if_pos (i.isLt.trans_eq last.symm),Plan.x,first,Nat.sub_zero]
      simpa [Nat.add_sub_of_le (Nat.le_of_not_lt hi)] using
        (right (i.val-Z.b) (by omega) j hj).symm
  · intro tr
    constructor
    · intro i hi j hj
      have hz := tr j (Nat.zero_le _) hj ⟨Z.b+i,by omega⟩
      rw [Plan.at_slot,first,if_neg (Nat.not_lt_zero _),if_neg (Nat.not_lt.mpr (Nat.le_add_right _ _)),
        if_pos (by dsimp;omega),Plan.x,first,Nat.sub_zero] at hz
      simpa using hz.symm
    · intro i hi j hj
      have hz := tr j (Nat.zero_le _) hj ⟨i,hi.trans_le inside⟩
      rw [Plan.at_slot,first,if_neg (Nat.not_lt_zero _),if_pos hi,Plan.y,last] at hz
      simpa [Nat.add_comm] using hz.symm

include first last lcap rcap in
theorem column_sign (j : Fin q) :
    phaseWeight (bank c q 0 Z.b U) (bank c q Z.b (r-Z.b) U) j = pairHits Z U j.val := by
  rw [phaseWeight,column_tally _ _ lcap,column_tally _ _ rcap,pairHits,
    first,last,zero_add,Nat.add_sub_of_le (Z.bc.trans Z.fit)]

include first last lcap rcap in
theorem applied (u : State (size (c*q))) :
    eval (word c q) u (moved c q Z U) = hitPhase Z U 0 q * u (input c q Z U) := by
  rw [moved,input,eval_word,hitPhase,← Finset.range_eq_Ico,← Fin.sum_univ_eq_sum_range]
  have same := Finset.sum_congr (s₁ := Finset.univ) (s₂ := Finset.univ)
    rfl (fun j (_ : j ∈ (Finset.univ : Finset (Fin q))) => column_sign Z U first last lcap rcap j)
  rw [same]

end Fourier.Staircase.Exchange.Pending
