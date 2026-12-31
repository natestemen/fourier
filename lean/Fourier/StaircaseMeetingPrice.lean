import Fourier.StaircaseMeetingBoundary

/-!
# Gate and live-wire bounds with an explicit edge implementation

The hand-off shares the profile bank with the crossing processor.
The additional storage for the compact frontier is linear in the
public area times the coordinate precision. No term in the cost is
multiplied by the number of exterior sectors.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Synthesis Port Peel RectangleSchedule RectangleSchedule.Geometry
open Exchange.OpenRun Strip

variable {b N p t r q m h n j k : ℕ} {s d : Orientation}
    {R : Shelf (allocation N p t b) b r q}

def moveRate (j : ℕ) := 44000*(8*(j+11))^7

theorem moves (p : ℕ) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    moveCost N p t b ≤ moveRate j * Mobile.step N p b := by
  let a := allocation N p t b
  have h : a.D^3 ≤ (8*(j+11)*(sizeBits N+p))^7 :=
    (Nat.pow_le_pow_right a.size_pos (by decide : 3 ≤ 7)).trans
      (Nat.pow_le_pow_left (allocation_root large ht) _)
  apply (Nat.mul_le_mul_left (44000*a.K) h).trans_eq
  rw [moveRate,Mobile.step,show a.K = Nat.sqrt (2*b)+1 from rfl]
  ring

def cellBill (N p b j l : ℕ) (K : Routine) :=
  (l+Mobile.rate K j+2*moveRate j)*Mobile.step N p b

theorem middle_length (I : Install m h R) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (K : Routine) (T : Lists.Format N p t b) {l : ℕ} (paid : I.script.Priced (l*Mobile.step N p b)) :
    (I.middle large K T).length ≤ r*q*cellBill N p b j l K := by
  apply (I.price large K T paid).trans
  apply Nat.mul_le_mul_left
  refine (Nat.add_le_add (Nat.add_le_add_left (processor_price K ht T large) _)
    (Nat.mul_le_mul_left 2 (moves p large ht))).trans_eq ?_
  unfold cellBill
  ring

theorem fitsHand (p k : ℕ) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    HandOff.count (allocation N p t b) ≤ capacity N p t b j k := by
  let a := allocation N p t b
  have d : a.D ≤ Public.scale j*(sizeBits N+p) :=
    (allocation_root large ht).trans (Nat.mul_le_mul_right _ (Nat.le_succ _))
  have l : a.D^3 ≤ (Public.scale j*(sizeBits N+p))^5 :=
    (Nat.pow_le_pow_right a.size_pos (by decide : 3 ≤ 5)).trans (Nat.pow_le_pow_left d _)
  apply (HandOff.price a (depth N p t b)).1.trans
  have aux : 700*a.K*a.D^3 ≤ 10^23*(Nat.sqrt (2*b)+1)*Public.scale j^5*(sizeBits N+p)^5 := by
    apply (Nat.mul_le_mul (Nat.mul_le_mul_right a.K (by decide : 700 ≤ 10^23)) l).trans_eq
    rw [show a.K = Nat.sqrt (2*b)+1 from rfl]
    ring
  apply aux.trans
  exact ((Nat.le_add_left _ _).trans (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _)

def more (N b k : ℕ) := k+20*b*(2+sizeBits N)
abbrev bank (N p t b j k : ℕ) := capacity N p t b j (more N b k)
abbrev work (N p t b j k : ℕ) := Site.fullSize b (bank N p t b j k)

theorem fitsRecord (R : Shelf (allocation N p t b) b r q) (j k : ℕ) :
    capacity N p t b j k + R.width ≤ work N p t b j k := by
  have e : R.width ≤ bitReserve b + 20*b*(2+sizeBits N) := R.size
  have extra : bitReserve b ≤ Site.tagBits b :=
    (Nat.le_add_right _ _).trans (Nat.le_add_right _ _)
  unfold work bank capacity Profile.width Profile.allowance more Site.fullSize
  omega

def build (large : b ≤ 2*N) (ht : t ≤ (N+1)^j) (room : r*q ≤ bitReserve b)
    (pairs : ∀ w : Window (b := b) r q, Pair (capacity N p t b j k) R w) :
    Install (bank N p t b j k) (capacity N p t b j k) R where
  script := ⟨fitsHand _ _ large ht,room,pairs⟩
  ports := reserve _ _ _ _ _ _
  wires := fitsRecord R _ _

theorem work_bound (K : Routine) (p k : ℕ) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j) :
    work N p t b j k ≤ k + (52+4*Profile.overheadRate)*b*(sizeBits N+p) +
      (10^32+10^23+33701)*Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5 := by
  apply (Mobile.space K ht large (more N b k)).trans
  apply Nat.add_le_add_right
  have two : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have bound := Nat.mul_le_mul_left (20*b) (show 2+sizeBits N ≤ 2*(sizeBits N+p) by omega)
  unfold more
  exact (Nat.add_le_add_right (Nat.add_le_add_left bound k) _).trans_eq (by ring)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
