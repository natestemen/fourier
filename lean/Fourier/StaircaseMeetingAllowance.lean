import Fourier.StaircaseMeetingSite
import Fourier.StaircaseMeetingRegion

/-!
# Paying for the local Boolean programs on the shared register

The same public reserve used by the profile circuits pays both
the reversible sort transcript and all the temporary axis arrays.
The estimate counts the width of the entire processor label each
time it is copied.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exchange.OpenRun.Padding.Active Strip Port Cauchy.Cuts Peel

namespace Adapter

variable {b m N p t j k r q : ℕ} {a : FiniteExterior.Plan}

def fee (a : FiniteExterior.Plan) := 10^15*a.K*a.D^5
abbrev Operations (N p t b : ℕ) :=
  Library (6*Exchange.Budget.ambient b) (allocation N p t b).d (fee (allocation N p t b))

theorem fee_big (a : FiniteExterior.Plan) : a.K*a.D^3 ≤ fee a :=
  Nat.mul_le_mul (Nat.le_mul_of_pos_left _ (by decide : 0 < 10^15))
    (Nat.pow_le_pow_right a.size_pos (by decide))

theorem depth_limit (a : FiniteExterior.Plan) : a.d ≤ a.D^5 :=
  (show a.d ≤ a.D from by have := a.depth;omega).trans (le_self_pow₀ a.size_pos (by decide))

theorem one (a : FiniteExterior.Plan) : Runs.one a ≤ 3*a.K*a.D^5 :=
  (Runs.one_bound a).trans (Nat.mul_le_mul_left _ (depth_limit a))

theorem packet (a : FiniteExterior.Plan) (h : ℕ) : length a h ≤ 10*a.K*a.D^5 :=
  (size a h).trans (Nat.mul_le_mul (by have := a.positive;omega) (depth_limit a))

theorem price (K : Synthesis.Routine) (a : FiniteExterior.Plan) (hd : 0 < a.d) (b h k : ℕ) :
    bill a hd b (fee a) h k ≤ 10^33*a.K*a.D^5 := by
  have pos : 1 ≤ a.K*a.D^5 := Nat.mul_pos a.positive (pow_pos a.size_pos _)
  have wk := Lists.qubits a (2*b) hd K
  have wh := packet a h
  have wl := packet a k
  have wi := one a
  rw [bill,windows,fee]
  linarith only [pos,wk,wh,wl,wi]

variable (pos : 0 < b) (large : b ≤ 2*N) (ht : t ≤ (N+1)^j)
    (T : Lists.Format N p t b) (normal : Lists.Canonical T)
    (ops : Operations N p t b) (d : Orientation)

include large ht in
theorem room (p b' : ℕ) :
    let a := allocation N p t b
    14000 * fee a + Runs.one a ≤ Profile.allowance N p b j b' := by
  let a := allocation N p t b
  have D : a.D ≤ Public.scale j*(sizeBits N+p) :=
    (allocation_root large ht).trans (Nat.mul_le_mul_right _ (Nat.le_succ _))
  have h : 14000*fee a + Runs.one a ≤ 10^23*a.K*a.D^5 := by
    rw [fee]
    linarith only [one a,Nat.zero_le (a.K*a.D^5)]
  have e : 14000*fee a + Runs.one a ≤
      10^23*(Nat.sqrt (2*b)+1)*Public.scale j^5*(sizeBits N+p)^5 := by
    apply (h.trans (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left D 5))).trans_eq
    rw [mul_pow,show a.K = Nat.sqrt (2*b)+1 from rfl,mul_assoc]
    ring
  exact e.trans ((Nat.le_add_left _ _).trans (Nat.le_add_right _ _))

def budget (k : ℕ) : Budget (setup pos large T normal ops) (capacity N p t b j k) where
  area := le_rfl
  rate := fee_big _
  old := fitsHand p k large ht
  new := reserve _ _ _ _ _ _
  scratch := by
    rw [add_assoc,add_comm]
    exact Nat.add_le_add_right (room large ht p k) _

def rate (j : ℕ) := 2*10^33*(8*(j+11))^7

include ht in
theorem priced (K : Synthesis.Routine) (R : Shelf (allocation N p t b) b r q)
    (w : Window (b := b) r q) (k : ℕ) :
    (buttons pos large T normal ops d (budget pos large ht T normal ops k) R w).cost ≤
      rate j * Mobile.step N p b := by
  let a := allocation N p t b
  let B := setup pos large T normal ops
  let L := budget pos large ht T normal ops k
  let h := R.full (.row w.cell.1)
  let y := R.full (.col w.cell.2)
  have f := cost B L (Sites.valley large p t) false d h y
    (Rebuild.valley _ _ (Sites.valley_ok large p t))
  have g := cost B L (Sites.peak large p t) true d h y
    (Rebuild.peak _ _ (Sites.peak_ok large p t))
  apply (Nat.add_le_add f g).trans
  have cost := price K a B.depth b h y
  have D : a.D^5 ≤ (8*(j+11)*(sizeBits N+p))^7 :=
    (Nat.pow_le_pow_right a.size_pos (by decide : 5 ≤ 7)).trans
      (Nat.pow_le_pow_left (allocation_root large ht) _)
  have h := cost.trans (Nat.mul_le_mul_left _ D)
  apply (Nat.add_le_add h h).trans_eq
  rw [rate,Mobile.step,show a.K = Nat.sqrt (2*b)+1 from rfl]
  ring

end Adapter
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
