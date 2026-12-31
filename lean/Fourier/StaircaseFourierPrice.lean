import Fourier.StaircaseFourierRegion
import Fourier.StaircaseMeetingRegion

/-!
# Cost of all meetings of a coherent Fourier branch

The fixed preparation charge is incurred once per rectangle. Only
one of the two rank factors needs a logarithmic bound. The other
fits in the square-root factor of the crossing work.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT CliffordT.Synthesis Sweep.Mobile.MeetingEdge
variable {n b m p : ℕ}

def storage (m p b : ℕ) := b*(sizeBits m+p)^6
def volume (m p b : ℕ) := b*Sweep.Mobile.step m p b

theorem rank_bound (big : M ≤ b) (small : b ≤ m) (p : ℕ) :
    ranks (b/M)*ranks (b/M) ≤ (Nat.sqrt (2*b)+1)*(sizeBits m+p) :=
  Nat.mul_le_mul ((Sweep.width_sqrt big).trans
    ((Nat.sqrt_le_sqrt (by omega : b ≤ 2*b)).trans (Nat.le_succ _)))
    ((Sweep.width_bits small).trans (Nat.le_add_right _ _))

theorem storage_le (m p b : ℕ) : storage m p b ≤ volume m p b := by
  have h : 2 ≤ sizeBits m := Nat.le_add_right _ _
  exact Nat.mul_le_mul_left b ((Nat.pow_le_pow_right (by omega : 0 < sizeBits m+p)
    (by decide : 6 ≤ 7)).trans (Nat.le_mul_of_pos_left _ (Nat.succ_pos _)))

def factor (K : Routine) (l a c e : ℕ) :=
  (2*M+1)*((2*M+1)*a) + 4*(2*M+1)*c +
    12*(2*M+1)*(l+Sweep.Mobile.rate K 4+2*moveRate 4) + e

def invoice (K : Routine) (m p b l a c : ℕ) :=
  bill m p b 4 l (a*storage m p b) (c*Profile.unit m p b) K

theorem sum_invoice (ws : List Sweep.Meeting) (K : Routine) (m p b l a c : ℕ) :
    (ws.map (invoice K m p b l a c)).sum =
      ws.length*(a*storage m p b) +
      (ws.map Sweep.Meeting.letters).sum*(c*Profile.unit m p b) +
      (ws.map Sweep.Meeting.cells).sum*cellBill m p b 4 l K := by
  induction ws with
  | nil => simp
  | cons w ws ih =>
    simp only [List.map_cons,List.length_cons,List.sum_cons,ih]
    unfold invoice bill
    ring

theorem total (D : Sweep.Layout n b) (K : Routine) (l a c e : ℕ)
    (big : M ≤ b) (small : b ≤ m) (p : ℕ) :
    (D.ledger.map (invoice K m p b l a c)).sum + e*storage m p b ≤
      factor K l a c e * volume m p b := by
  rw [sum_invoice, factor,add_mul,add_mul,add_mul]
  refine Nat.add_le_add (Nat.add_le_add (Nat.add_le_add ?_ ?_) ?_)
    (Nat.mul_le_mul_left _ (storage_le _ _ _))
  · have h := D.rectangle_bound.trans (Nat.mul_le_mul (Bands.slots_le big)
      (Nat.mul_le_mul (Bands.slots_le big) (rank_bound big small p)))
    apply (Nat.mul_le_mul_right _ h).trans_eq
    unfold storage volume Sweep.Mobile.step
    ring
  · have h := D.letter_bound.trans (Nat.mul_le_mul_left _
      ((Sweep.width_bits small).trans (Nat.le_add_right _ p)))
    apply (Nat.mul_le_mul_right _ h).trans_eq
    unfold Profile.unit volume Sweep.Mobile.step
    ring
  · apply (Nat.mul_le_mul_right _ D.cell_bound).trans_eq
    unfold cellBill volume
    ring

theorem half_total (D : Sweep.Layout n b) (K : Routine) (l a c e : ℕ)
    (big : M ≤ b) (small : b ≤ m) (p : ℕ) (late : Bool) :
    ((ledger D late).map (invoice K m p b l a c)).sum + e*storage m p b ≤
      factor K l a c e * volume m p b := by
  apply le_trans _ (total D K l a c e big small p)
  rw [Sweep.Layout.ledger,List.map_append,List.sum_append]
  cases late
  · exact Nat.add_le_add_right (Nat.le_add_right _ _) _
  · exact Nat.add_le_add_right (Nat.le_add_left _ _) _

end Fourier.Staircase.Transform
