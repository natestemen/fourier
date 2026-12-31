import Fourier.StaircaseEndCapacity

/-!
# Endpoint cost at the common meeting rate

An edge pays for four hand-offs and two snapshots. Its binary search
is charged per reserved slot. Neither charge depends on the number of
live exterior labels in the coherent state.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Budget
open Sweep Sweep.Mobile.MeetingEdge Cauchy.Cuts.Runs Peel CliffordT CliffordT.Synthesis Strip

variable {N p t b n h j k c L r q : ℕ}

def scanRate (j c : ℕ) := 12 + 4*moveRate j + 1200000*c

def rate (K : Routine) (j u v c : ℕ) := lineRate K j u v + 2*scanRate j c

def bill (K : Routine) (N p b j k h u v c : ℕ) (w : Meeting) :=
  240*k + 14*h + 145*carrier N b + w.letters*(rate K j u v c * unit N p b)

theorem power {d : ℕ} (N p b : ℕ) (le : d ≤ 6) :
    (Nat.sqrt (2*b)+1)*(sizeBits N+p)^d ≤ unit N p b := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  exact Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) le)

/-- Letter costs need one less power of precision than crossing costs.
The same input letter can occur at several ranks. -/
theorem letter_move (p : ℕ) (small : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    moveCost N p t b ≤ moveRate j * unit N p b := by
  let a := allocation N p t b
  have h : a.D^3 ≤ (8*(j+11)*(sizeBits N+p))^6 :=
    (Nat.pow_le_pow_right a.size_pos (by decide : 3 ≤ 6)).trans
      (Nat.pow_le_pow_left (allocation_root small ht) _)
  apply (Nat.mul_le_mul_left (44000*a.K) h).trans
  rw [moveRate,unit,show a.K = Nat.sqrt (2*b)+1 from rfl]
  apply le_trans _ (Nat.mul_le_mul_right _
    (Nat.mul_le_mul_left 44000 (Nat.pow_le_pow_right (by omega : 0 < 8*(j+11))
      (by decide : 6 ≤ 7))))
  exact le_of_eq (by ring)

theorem per_line (small : b ≤ 2*N) (ht : t ≤ (N+1)^j) (p c : ℕ) :
    2*one (allocation N p t b)+4*moveCost N p t b +
      Stream.cost b (Unsigned.budget c N p b) ≤ scanRate j c * unit N p b := by
  have s := power N p b (show 1 ≤ 6 by decide)
  rw [pow_one] at s
  have u : one (allocation N p t b) ≤ 4*unit N p b :=
    (leading _ _ _ _).trans (by rw [Nat.mul_assoc]; exact Nat.mul_le_mul_left _ s)
  have m := letter_move p small ht
  have v : Unsigned.budget c N p b ≤ 40000*c*unit N p b := by
    rw [Unsigned.budget,Nat.mul_assoc (40000*c)]
    exact Nat.mul_le_mul_left _ (power _ _ _ (by decide))
  have l := (Factor.bits small).trans (bit_unit N p b)
  rw [Stream.cost,LocalRows.width,scanRate]
  linarith only [l,u,m,v]

theorem fixed (small : b ≤ 2*N) (ht : t ≤ (N+1)^j) (p c : ℕ) (le : r+q ≤ L) :
    Stream.total N p t b r q L (Unsigned.budget c N p b) ≤
      carrier N b + L*(scanRate j c * unit N p b) := by
  rw [Stream.total,Nat.add_assoc]
  apply Nat.add_le_add (bits N b)
  apply (Nat.add_le_add_right (Nat.mul_le_mul_right _ le) _).trans
  rw [← Nat.mul_add]
  exact Nat.mul_le_mul_left _ (per_line small ht p c)

variable {R : Shelf (allocation N p t b) b r q}

theorem encoder_cost (small : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (D : Stream.Encoder R h (Unsigned.budget c N p b) (total N p t b j k c h))
    (le : r+q ≤ L) (paid : D.compress.size ≤ k) :
    D.price L ≤ 30*k+7*h+50*carrier N b + L*(scanRate j c*unit N p b) := by
  have s := fixed small ht p c le
  have u := record R
  have v := store N b
  rw [Stream.Encoder.price]
  omega

variable {s : Orientation} {W : Tile n} {Y : W.place.Exit s} {A : W.Shapes} {d : Orientation}
    {fit : n ≤ b} {large : b ≤ 2*N} {u v : ℕ}
    (C : Formats W Y A d (W.roots Y) fit large p t k)
    (ht : t ≤ (N+1)^j) (K : Routine)
    (P : Words N p t b (tagWidth b) u) (Q : Words N p t b (storeSize b) v)
    (I : Install (processor N p t b j k c h) h (spec W A d fit N p t))
    (T : Port.Lists.Format N p t b) (law : Unsigned.Compiler c)
    (E : Formats.Streaming Y I T (Unsigned.budget c N p b))
    (norm : Port.Lists.Canonical T) (small : (W.meeting A d).cells ≤ bitReserve b)

def pair :=
  C.stream ht K P Q I T (Unsigned.query law large p t) E norm small

theorem price (old : E.entry.compress.size ≤ k) (new : E.exit.compress.size ≤ k) :
    (pair C ht K P Q I T law E norm small).old.length +
      (pair C ht K P Q I T law E norm small).new.length ≤
      bill K N p b j k h u v c (W.meeting A d) := by
  apply (C.stream_cost ht K P Q I T (Unsigned.query law large p t) E norm small).trans
  have lines := Reserve.lines_le W A d
  have fst := encoder_cost large ht E.entry lines old
  have snd := encoder_cost large ht E.exit lines new
  rw [bill,rate]
  linarith only [fst,snd]

end Fourier.Staircase.Profile.EdgeScan.Budget
