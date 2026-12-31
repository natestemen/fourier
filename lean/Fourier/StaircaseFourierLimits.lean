import Fourier.StaircaseFourierRouted
import Fourier.StaircaseBisectProgram
import Fourier.StaircaseWeightBridge
import Fourier.StaircaseRoutingRates

/-!
# Dimension and precision bounds for the local Fourier charge

The padded event count controls the routing cost. The activation
of one precision slot is charged on actual signed paths. Neither
count is multiplied by the number of saved files.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT CliffordT.Synthesis
variable {b m p n a r w u k e D C H J L G : ℕ}

abbrev call (b : ℕ) : Call := ⟨.fourier,b,b⟩
def radius (b : ℕ) := Nat.sqrt (2*b)+1

theorem volume_le (hb : 1 ≤ b) (m p : ℕ) :
    (volume m p b : ℝ) ≤ (call b).work * (3*((sizeBits m+p:ℕ):ℝ)^7) := by
  have h : (radius b : ℝ) ≤ 3*(b:ℝ)^(1/2:ℝ) :=
    Sweep.allocation_capacity (N := m) (p := p) (t := slots m) hb
  change ((b*(radius b*(sizeBits m+p)^7):ℕ):ℝ) ≤ _
  rw [Nat.cast_mul,Nat.cast_mul,Nat.cast_pow,Routing.work_eq]
  apply (mul_le_mul_of_nonneg_left (mul_le_mul_of_nonneg_right h
    (by positivity : 0 ≤ ((sizeBits m+p:ℕ):ℝ)^7)) (Nat.cast_nonneg b)).trans_eq
  change _ = (b:ℝ)*(b:ℝ)^(1/2:ℝ)*_
  ring

theorem allowance (big : M ≤ b) (small : b ≤ m) : 8*quota b ≤ slots m := by
  have h1 : 2*M+1 ≤ 3*b := by have := (show 1 ≤ M by decide).trans big; omega
  have h2 : ranks (b/M) ≤ b :=
    (ranks_le (Nat.div_pos big (by decide))).trans (Nat.div_le_self b M)
  have h3 : 384 ≤ b := (by decide : 384 ≤ M).trans big
  unfold quota slots
  apply (Nat.mul_le_mul_left 8 (Nat.mul_le_mul
    (Nat.mul_le_mul_right b (Nat.mul_le_mul_left 16 h1)) h2)).trans
  apply le_trans _ (Nat.pow_le_pow_left (small.trans (Nat.le_succ _)) 4)
  exact (show 8*(16*(3*b)*b*b) = 384*b^3 by ring).le.trans
    ((Nat.mul_le_mul_right _ h3).trans_eq (by ring))

def moveFactor (H C J : ℕ) := 2*(H+H*H)*((180*C+50000)*J^5)

theorem movement (hs : u ≤ H*b) (he : e ≤ H*b) (hk : k ≤ H*radius b)
    (hd : D ≤ J*(sizeBits m+p)) (C : ℕ) :
    2*(u+e*k)*((180*C+50000)*D^5) ≤ moveFactor H C J * volume m p b := by
  have h : 1 ≤ sizeBits m+p := by unfold sizeBits; omega
  have e2 := Nat.pow_le_pow_right h (show 5 ≤ 7 by decide)
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left 2 (Nat.add_le_add
    (hs.trans (Nat.le_mul_of_pos_right _ (show 0 < radius b from Nat.succ_pos _)))
    (Nat.mul_le_mul he hk))) (Nat.mul_le_mul_left (180*C+50000)
      ((Nat.pow_le_pow_left hd 5).trans ((mul_pow _ _ _).le.trans
        (Nat.mul_le_mul_left _ e2))))).trans_eq
  unfold moveFactor volume Sweep.Mobile.step radius
  ring

def wireFactor (L H C J : ℕ) := L + H*((C+248)*J^4)

theorem memory (hs : u ≤ H*b) (hw : n + a*r+w ≤ L*storage m p b)
    (hd : D ≤ J*(sizeBits m+p)) (C : ℕ) :
    bank n a r w D C u ≤ wireFactor L H C J * storage m p b := by
  have h : 1 ≤ sizeBits m+p := by unfold sizeBits; omega
  have s : Routing.tape u D C ≤ H*b*((C+248)*(J^4*(sizeBits m+p)^6)) := by
    apply Nat.mul_le_mul hs
    apply Nat.mul_le_mul_left
    exact (Nat.pow_le_pow_left hd 4).trans ((mul_pow _ _ _).le.trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right h (by decide))))
  unfold bank
  have eq : n+Routing.tape u D C+a*r+w = (n+a*r+w) + Routing.tape u D C := by omega
  rw [eq]
  apply (Nat.add_le_add hw s).trans_eq
  unfold wireFactor storage
  ring

end Fourier.Staircase.Transform
