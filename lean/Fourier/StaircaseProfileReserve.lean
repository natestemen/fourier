import Fourier.StaircaseProfileSplice

/-!
# Public endpoint workspace

The header, one-line matching, permutation digits and the two tableau
tapes have linear total length in the public width. The two preparation
pulses run in sequence. Their scratch bounds hold even when the common
workspace also contains the crossing circuit.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel RectangleSchedule.UnitGrid.Chunks

variable {N p t b m j : ℕ}

def extra (N p b j : ℕ) :=
  4*b*(sizeBits N+3) + (33700*(Public.scale j*(sizeBits N+p))^2 + 1) +
    10^23*(Nat.sqrt (2*b)+1)*Public.scale j^5*(sizeBits N+p)^5

theorem workspace (N p b j : ℕ) :
    extra N p b j ≤ 12*b*(sizeBits N+p) +
      (10^23+33701)*Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5 := by
  have two : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have sp : 0 < Public.scale j := Nat.succ_pos _
  let D := Public.scale j*(sizeBits N+p)
  have pos : 1 ≤ D := by unfold D; change 0 < _; positivity
  have le : D^2 ≤ (Nat.sqrt (2*b)+1)*D^5 :=
    (Nat.pow_le_pow_right pos (by decide : 2 ≤ 5)).trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _))
  have one : 1 ≤ (Nat.sqrt (2*b)+1)*D^5 := by change 0 < _; positivity
  have front : 4*b*(sizeBits N+3) ≤ 12*b*(sizeBits N+p) := by
    calc
      _ ≤ 4*b*(3*(sizeBits N+p)) := Nat.mul_le_mul_left _ (by omega)
      _ = _ := by ring
  unfold extra
  apply le_trans _ (Nat.add_le_add_right front _)
  rw [Nat.add_assoc]
  apply Nat.add_le_add_left
  have h : 33700*D^2+1 ≤ 33700*((Nat.sqrt (2*b)+1)*D^5) + (Nat.sqrt (2*b)+1)*D^5 :=
    Nat.add_le_add (Nat.mul_le_mul_left _ le) one
  exact (Nat.add_le_add_right h _).trans_eq (by dsimp [D]; ring)

theorem precision (ht : t ≤ (N+1)^j) :
    sizeBits N + 2 + (allocation N p t b).r + 1 ≤ Public.scale j*(sizeBits N+p) := by
  have h := localBits_le (p := p) ht
  have big : sizeBits N ≥ 2 := Nat.le_add_right _ _
  simp only [allocation,Public.scale,Nat.add_mul,Nat.mul_assoc] at h ⊢
  omega

theorem field_size (b : ℕ) : tagWidth b ≤ Site.tagBits b := by
  rw [tagWidth,Site.tagBits,Binary.width]
  exact Nat.add_le_add_left (Nat.mul_le_mul_left _ (Nat.le_add_right _ _)) _

theorem output (N p t b m j : ℕ) :
    externalBits N p t b ≤ Site.fullSize b (extra N p b j + m) := by
  have := field_size b
  rw [external_eq,Site.fullSize,extra,Nat.mul_add,Nat.mul_left_comm b 4,← Nat.mul_assoc 4]
  rw [tagWidth] at this
  omega

theorem signed_space (ht : t ≤ (N+1)^j) :
    radixWidth N p t b ≤ Site.fullSize b (extra N p b j + m) := by
  have e := (Digit.scratch_bound _ _).trans
    (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (precision (p := p) (b := b) ht) 2))
  have f : 2*b*(sizeBits N+2) + 2*b*(sizeBits N+2) ≤ 4*b*(sizeBits N+3) := by
    rw [← Nat.add_mul,← Nat.add_mul,show 2+2 = 4 by rfl]
    exact Nat.mul_le_mul_left _ (by omega)
  have := field_size b
  simp only [radixWidth,Factor.wires,Factor.size,Factor.front,Site.fullSize,extra]
  omega

theorem tapes (size : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    {q : ℕ} (cap : q ≤ tagWidth b) : Fits N p t b q (extra N p b j + m) := by
  have a := cap.trans (field_size b)
  have front : 2*b*(2+sizeBits N+1) ≤ 4*b*(sizeBits N+3) :=
    Nat.mul_le_mul (Nat.mul_le_mul_right _ (by decide)) (by omega)
  apply (Public.space (p := p) (h := 2*b) (u := q) size ht).trans
  simp only [Site.fullSize,extra,allocation]
  omega

theorem old_space (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Fits N p t b (tagWidth b) (extra N p b j + m) :=
  tapes size ht le_rfl

theorem new_space (size : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    Fits N p t b (storeSize b) (extra N p b j + m) :=
  tapes size ht (Nat.le_add_right _ _)

end Fourier.Staircase.Profile
