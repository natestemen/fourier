import Fourier.StaircaseFourierLimits

/-!
# One bank for the whole invocation

The classical name tapes and the resident processor have different
lifetimes. All covers used for the following bound are on the public
size. No agreement of branch dimensions is required.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT CliffordT.Synthesis Sweep.Mobile.MeetingEdge

variable {b m p k h n a r w u e D C H J L U G : ℕ}

def overhead := (52+4*Profile.overheadRate) +
    3*((10^32+10^23+33701)*Peel.Public.scale 4^5) + 19

theorem radius_le (hb : 1 ≤ b) : radius b ≤ 3*b := by
  have l := Nat.sqrt_le_self (2*b)
  unfold radius
  omega

theorem payload_bound (K : Routine) (big : M ≤ b) (small : b ≤ m) (p k h : ℕ) :
    payload b m p k + tagBits b h ≤ h + k + overhead*storage m p b := by
  have d : 1 ≤ sizeBits m+p := by unfold sizeBits; omega
  have w := work_bound (N := m) (b := b) K p k (by omega) (le_refl ((m+1)^4))
  have a := Nat.mul_le_mul_left ((52+4*Profile.overheadRate)*b)
    (Nat.le_self_pow (by decide : 6 ≠ 0) (sizeBits m+p))
  have c := Nat.mul_le_mul (Nat.mul_le_mul_left ((10^32+10^23+33701)*Peel.Public.scale 4^5)
    (radius_le ((by decide : 1 ≤ M).trans big)))
    (Nat.pow_le_pow_right d (by decide : 5 ≤ 6))
  have z := fixed_le big small p h
  unfold overhead payload wires slots storage at *
  unfold radius at c
  linarith only [w,a,c,z]

structure PlanLimits (b m p n a r w D u k e H J L : ℕ) : Prop where
  bank : u ≤ H*b
  events : e ≤ H*b
  request : k ≤ H*radius b
  size : D ≤ J*(sizeBits m+p)
  memory : n+a*r+w ≤ L*storage m p b

variable (limits : PlanLimits b m p n a r w D u k e H J L)
    (S : Routing.Resident.Schedule n a r w D C u k e)

include limits in
theorem bank_limits : bank n a r w D C u ≤ wireFactor L H C J * storage m p b :=
  memory limits.bank limits.memory limits.size C

include limits in
theorem gate_limits {x : Bits n} {φ : Equiv.Perm (Fin a)} {gs : Circuit (a*r+w)}
    (valid : S.Valid x φ gs) (cost : gs.length ≤ G*volume m p b) :
    S.program.length ≤ (G+moveFactor H C J)*volume m p b := by
  rw [add_mul]
  exact (S.gates valid).trans (Nat.add_le_add cost
    (movement limits.bank limits.events limits.request limits.size C))

theorem local_price {T : Rates} {g t l : ℕ} (hb : 1 ≤ b)
    (gates : g ≤ G*volume m p b) (space : l ≤ L*storage m p b)
    (hg : 3*(G:ℝ) ≤ T.gates) (hs : (L:ℝ) ≤ T.space)
    (time : (t:ℝ) ≤ (call b).work * (T.time * ((sizeBits m+p:ℕ):ℝ)^T.degree)) :
    LocalCost T m p (call b) g t l := by
  constructor
  · have h : (g:ℝ) ≤ G * (volume m p b : ℝ) := by exact_mod_cast gates
    have hn : 0 ≤ (call b).work := by change 0 ≤ (b:ℝ)^(3/2:ℝ); positivity
    apply (h.trans (mul_le_mul_of_nonneg_left (volume_le hb m p) (Nat.cast_nonneg G))).trans
    apply le_trans _ (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hg
      (pow_nonneg (Nat.cast_nonneg _) _)) hn)
    exact le_of_eq (by ring)
  · exact time
  · have h : (l:ℝ) ≤ L * ((b:ℝ)*((sizeBits m+p:ℕ):ℝ)^6) := by
      unfold storage at space
      exact_mod_cast space
    apply h.trans
    change _ ≤ (b:ℝ)*_
    apply le_trans _ (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right hs
      (pow_nonneg (Nat.cast_nonneg _) _)) (Nat.cast_nonneg b))
    exact le_of_eq (by ring)

end Fourier.Staircase.Transform
