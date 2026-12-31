import Fourier.StaircaseProfileAdapter

/-!
# One public capacity for every classical conversion

The three conversions may use the same scratch. Besides that budget
and the crossing machine, only linear-size registers and the sampler
workspace need to be allocated. All sizes are public.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Boolean Sweep Peel RectangleSchedule.UnitGrid.Chunks

def carrier (N b : ℕ) := 4*b*(sizeBits N+3) + tagWidth b
def overheadRate := 12 + (12*(2*M+1)+5)*2

variable {N p t b q m k j : ℕ}

theorem raw_size (N b : ℕ) : Format.raw N b ≤ carrier N b := by
  rw [Format.raw,Factor.size,Factor.front,carrier,← Nat.add_assoc,← Nat.add_mul,← Nat.add_mul]
  exact Nat.add_le_add_right (Nat.mul_le_mul_left _ (by omega)) _

theorem ordinary_size (N p t b : ℕ) : externalBits N p t b ≤ carrier N b := by
  rw [external_eq,carrier,Nat.mul_add,Nat.mul_left_comm b 4,← Nat.mul_assoc 4]
  exact Nat.add_le_add_left (Nat.le_add_left _ _) _

theorem tape_size (N p t : ℕ) (cap : q ≤ tagWidth b) :
    Format.tapeWidth N p t b q ≤ carrier N b := by
  simp only [Format.tapeWidth,Tape.front,carrier,allocation]
  exact Nat.add_le_add (Nat.mul_le_mul (Nat.mul_le_mul_right _ (by decide)) (by omega)) cap

theorem overhead_size (N b : ℕ) : Adapter.overhead N b ≤ 9*carrier N b := by
  have h : Factor.front (sizeBits N) (2*b) ≤ 4*b*(sizeBits N+3) :=
    Nat.mul_le_mul (Nat.mul_le_mul_right _ (by decide)) (by omega)
  unfold Adapter.overhead carrier tagWidth
  omega

theorem carrier_size (large : b ≤ 2*N) (p : ℕ) :
    carrier N b ≤ overheadRate*b*(sizeBits N+p) := by
  have big : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have h := Factor.bits large
  have a : 4*b*(sizeBits N+3) ≤ 12*b*(sizeBits N+p) :=
    (Nat.mul_le_mul_left (4*b) (show sizeBits N+3 ≤ 3*(sizeBits N+p) by omega)).trans_eq (by ring)
  have t : tagWidth b ≤ (12*(2*M+1)+5)*b*sizeBits b := by
    rw [tagWidth]
    exact (Nat.add_le_add_right (store_bound b) _).trans_eq (by ring)
  have s := t.trans (Nat.mul_le_mul_left _ (show sizeBits b ≤ 2*(sizeBits N+p) by omega))
  exact (Nat.add_le_add a s).trans_eq (by rw [overheadRate];ring)

def allowance (N p b j k : ℕ) := extra N p b j + (k + 2*carrier N b)
def width (N p b j k m : ℕ) := allowance N p b j k + m

theorem inside (N p b j k m : ℕ) :
    Site.fullSize b (extra N p b j + m) ≤ Site.fullSize b (width N p b j k m) := by
  unfold Site.fullSize width allowance
  omega

theorem outside (N p t b j k m : ℕ) :
    externalBits N p t b ≤ Site.fullSize b (width N p b j k m) :=
  (output _ _ _ _ _ j).trans (inside _ _ _ _ _ _)

theorem shared (large : b ≤ 2*N) (p j k m : ℕ) :
    Site.fullSize b (width N p b j k m) ≤ m + k + (12+4*overheadRate)*b*(sizeBits N+p) +
      (10^23+33701)*Public.scale j^5*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^5 := by
  have tag : Site.tagBits b ≤ 2*carrier N b := by
    unfold Site.tagBits Binary.width carrier tagWidth
    rw [Nat.mul_add]
    omega
  have h := carrier_size large p
  have e := workspace N p b j
  rw [Site.fullSize,width,allowance,Nat.add_mul 12,Nat.add_mul,Nat.mul_assoc 4 overheadRate,
    Nat.mul_assoc 4]
  omega

structure Change (m n k : ℕ) where
  forward : Job m n
  backward : Job n m
  work : max forward.size backward.size ≤ k

namespace Change
variable {a c : ℕ} (U : Change a c k)

def Links (x : Bits a) (y : Bits c) :=
  U.forward.program.answer U.forward.output x = y ∧ U.backward.program.answer U.backward.output y = x

def mount (left : a ≤ carrier N b) (right : c ≤ carrier N b) (p j m : ℕ) :
    Bridge a c (Site.fullSize b (width N p b j k m)) where
  forward := U.forward
  backward := U.backward
  room := by
    have := U.work
    unfold Site.fullSize width allowance
    omega

theorem price (left : a ≤ carrier N b) (right : c ≤ carrier N b) (p j m : ℕ) :
    (U.mount left right p j m).cost ≤ 60*k + 8*carrier N b := by
  have := U.work
  simp only [Bridge.cost,mount]
  omega

end Change
end Fourier.Staircase.Profile
