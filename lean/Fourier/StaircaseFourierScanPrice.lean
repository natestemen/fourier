import Fourier.StaircaseFourierScanner

/-!
# Full charge for streaming the two endpoints

The same scratch work may be present at every meeting. Charge it
once per rectangle and charge traversal at the lower letter rate,
so that revisiting a letter at different ranks fits the gate bound.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Transform.Timed.Factory
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes
open CliffordT CliffordT.Synthesis RectangleSchedule.UnitGrid.Arbitrary
open Sweep Sweep.Mobile.MeetingEdge Port BandKernel.Transport

variable {m n b p k q r base per : ℕ} {s d : Orientation} {fit : n ≤ b}
  {ks : List RectangleSchedule.Cell} {W : Tile n} {A : W.Shapes}
  {order : ks.Perm (W.cells ++ W.rest)} {F : Factory m p b k}
  {space : (W.meeting A d).cells ≤ bitReserve b}

open Profile.EdgeScan Peel
variable {c l u v z H J : ℕ}

def liveRate (H c : ℕ) := H + (36+13*Profile.overheadRate) +
  (10^32+2*10^23+67406+40000*c)*(3*Public.scale 4^5)

theorem scanLimit (F : Factory m p b (scanExtra m p b r c))
    (scratch : r ≤ H*storage m p b) :
    payload b m p (scanExtra m p b r c) ≤ liveRate H c * storage m p b := by
  have hb : 1 ≤ b := F.pos
  have hp : 0 < sizeBits m+p := Nat.add_pos_left (Nat.add_pos_left (by decide) _) _
  have hs : Nat.sqrt (2*b)+1 ≤ 3*b := by have := Nat.sqrt_le_self (2*b);omega
  have h : Budget.scale m p b 4 ≤ 3*Public.scale 4^5 * storage m p b := by
    apply (Nat.mul_le_mul (Nat.mul_le_mul_left _ hs)
      (Nat.pow_le_pow_right hp (by decide : 5 ≤ 6))).trans_eq
    unfold storage
    ring
  apply (scanSpace F).trans
  rw [liveRate,Nat.add_mul _ _ (storage m p b),Nat.add_mul H,Nat.mul_assoc (10^32+2*10^23+67406+40000*c)]
  apply Nat.add_le_add _ (Nat.mul_le_mul_left _ h)
  apply Nat.add_le_add scratch
  unfold storage
  rw [Nat.mul_assoc]
  exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.le_self_pow (by decide) _))

theorem overhead (F : Factory m p b (scanExtra m p b r c)) (z : ℕ) :
    Profile.EdgeScan.Region.fixed m p (slots m) b 4 r z ≤
      520*payload b m p (scanExtra m p b r c) + z := by
  let w := Profile.EdgeScan.Region.work m p (slots m) b 4 r c
  have e : w + Chunks.Position.cutBits b = payload b m p (scanExtra m p b r c) := by
    unfold w Profile.EdgeScan.Region.work
    rw [scanBank]
    rfl
  have width := Profile.EdgeScan.Region.width F.large p (slots m) 4 r c
  have core : Profile.EdgeScan.Region.core m p (slots m) b 4 ≤ w := by
    unfold w Profile.EdgeScan.Region.work Site.fullSize Profile.EdgeScan.Region.bank
      Budget.processor Profile.width Budget.extra
    omega
  have carrier : Profile.carrier m b ≤ w := by
    unfold w Profile.EdgeScan.Region.work Site.fullSize Profile.EdgeScan.Region.bank
      Budget.processor Profile.width Profile.allowance
    omega
  have cost : Outside.changeCost m p (slots m) b r ≤ 60*w := by
    unfold Outside.changeCost
    unfold w
    omega
  rw [← e, Profile.EdgeScan.Region.fixed]
  unfold w at *
  omega

def fixedRate (H J c : ℕ) := 520*liveRate H c + J

theorem setup (F : Factory m p b (scanExtra m p b r c)) (scratch : r ≤ H*storage m p b)
    (control : z ≤ J*storage m p b) :
    Profile.EdgeScan.Region.fixed m p (slots m) b 4 r z ≤ fixedRate H J c * storage m p b := by
  apply (overhead F z).trans
  rw [fixedRate,Nat.add_mul,Nat.mul_assoc]
  exact Nat.add_le_add (Nat.mul_le_mul_left _ (scanLimit F scratch)) control

end Fourier.Staircase.Transform.Timed.Factory
