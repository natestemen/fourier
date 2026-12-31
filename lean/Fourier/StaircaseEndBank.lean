import Fourier.StaircaseEndTogether
import Fourier.StaircaseMeetingWideRegion

/-!
# The common physical bank for a region

The extra room for the endpoint passes also suffices for both compact
address copies and the Boolean changes of the singleton tape.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Region
open RectangleSchedule RectangleSchedule.UnitGrid Chunks Sweep Sweep.Mobile
open Sweep.Mobile.MeetingEdge Strip CliffordT CliffordT.Synthesis

abbrev core (N p t b j : ℕ) := Mobile.capacity N p t b j 0
abbrev bank (N p t b j k c : ℕ) := Budget.processor N p t b j k c (core N p t b j)
abbrev work (N p t b j k c : ℕ) := Site.fullSize b (bank N p t b j k c)
abbrev total (N p t b j k c : ℕ) := work N p t b j k c + Position.cutBits b

def fixed (N p t b j k z : ℕ) :=
  2*Outside.changeCost N p t b k + 240*k + 14*core N p t b j + 145*carrier N b + z

def per (K : Routine) (N p b j u v c : ℕ) :=
  Budget.rate K j u v c * unit N p b

variable {N p t b j k c n : ℕ} {W : Tile n}

theorem wide (N p t b j k c : ℕ) :
    MeetingEdge.bank N p t b j k ≤ bank N p t b j k c := by
  have h : 20*b*(2+sizeBits N) ≤ 5*carrier N b := by
    have u : 4*b*(sizeBits N+3) ≤ carrier N b := Nat.le_add_right _ _
    apply le_trans _ (Nat.mul_le_mul_left 5 u)
    rw [show 5*(4*b*(sizeBits N+3)) = 20*b*(sizeBits N+3) by ring]
    exact Nat.mul_le_mul_left _ (by omega)
  unfold bank Budget.processor Budget.extra core MeetingEdge.bank Mobile.capacity more
    Profile.width Profile.allowance
  omega

theorem ports (N p t b j k c : ℕ) :
    Particle.Tagged.data (allocation N p t b) ≤ bank N p t b j k c :=
  (Mobile.fits N p t b j (more N b k)).trans (wide _ _ _ _ _ _ _)

theorem room (N p t b j k c : ℕ) :
    externalBits N p t b ≤ work N p t b j k c :=
  Profile.outside N p t b j k _

theorem width (large : b ≤ 2*N) (p t j k c : ℕ) :
    externalBits N p t b + Position.cutBits b + Position.cutBits b + k ≤ work N p t b j k c :=
  (Outside.widths large).trans (Nat.add_le_add_right (wide N p t b j k c) _)

theorem workspace (K : Routine) (ht : t ≤ (N+1)^j) (large : b ≤ 2*N) (p k c : ℕ) :
    total N p t b j k c ≤ k + (36+13*overheadRate)*b*(sizeBits N+p) +
      (10^32+2*10^23+67406+40000*c)*Budget.scale N p b j := by
  have pos : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have le : sizeBits b ≤ 2*(sizeBits N+p) := by have := Factor.bits large;omega
  have bound : Position.cutBits b ≤ 12*b*(sizeBits N+p) := by
    apply le_trans _ ((Nat.mul_le_mul_left (6*b) le).trans_eq (by ring))
    unfold Position.cutBits Binary.width
    exact le_of_eq (by ring)
  apply (Nat.add_le_add (Budget.work_bound K ht large p k c 0) bound).trans_eq
  ring

end Fourier.Staircase.Profile.EdgeScan.Region
