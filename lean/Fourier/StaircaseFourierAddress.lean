import Fourier.StaircaseFourierMeetings
import Fourier.StaircaseEncoding

/-!
# Concrete tag and payload layout for the two Fourier regions

The register is a padded cut, a size, a spectator, and one optional
tableau per oriented band. The cut can be reused throughout the sweep.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT Chunks.Binary

variable {b h q n Q m p : ℕ} {R : Type}

def index (b : ℕ) : Key b ≃ Fin (2*Bands.slots b) :=
  (Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans finProdFinEquiv

def fileBits (b : ℕ) := 2*Bands.slots b*(width b (b/M)+1)

def fileCode (u : File n b) : Bits (fileBits b) :=
  fields fun i : Fin (2*Bands.slots b) => memory b (b/M) (u ((index b).symm i))

theorem file_inj : Function.Injective (fileCode (n := n) (b := b)) := by
  intro u v he
  funext i
  have hs : count n i ≤ b/M := min_le_left _ _
  apply memory_inj (hs.trans (Nat.div_le_self _ _)) hs
  obtain ⟨j,rfl⟩ := (index b).symm.surjective i
  exact congrFun (fields_inj he) j

theorem file_le (big : M ≤ b) : fileBits b ≤ 12*b*sizeBits b := by
  have h : 1 ≤ (b/M)*sizeBits b :=
    Nat.mul_pos (Nat.div_pos big (by decide)) (show 0 < sizeBits b by unfold sizeBits; omega)
  have w : width b (b/M)+1 ≤ 3*((b/M)*sizeBits b) := by
    unfold Chunks.Binary.width
    linarith
  apply (Nat.mul_le_mul_left (2*Bands.slots b) w).trans
  rw [show 2*Bands.slots b*(3*(b/M*sizeBits b)) = 6*(Bands.slots b*(b/M))*sizeBits b by ring]
  exact (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 6 (Bands.slots_width _))).trans_eq (by ring)

def tagBits (b h : ℕ) := sizeBits b + (h + fileBits b)

def tagCode (b : ℕ) (ref : R ↪ Bits h) : Tag b R ↪ Bits (tagBits b h) where
  toFun z := Fin.append (number b z.1.val) (Fin.append (ref z.2.1) (fileCode z.2.2))
  inj' := by
    rintro ⟨d,u,f⟩ ⟨e,v,g⟩ eq
    obtain ⟨a,c⟩ := pieces eq
    have de := Fin.ext (number_inj (Nat.le_of_lt_succ d.isLt) (Nat.le_of_lt_succ e.isLt) a)
    subst e
    obtain ⟨j,k⟩ := pieces c
    exact congrArg (Sigma.mk d) (Prod.ext (ref.injective j) (file_inj k))

def address (ref : R ↪ Bits h) (room : q + tagBits b h ≤ Q) : Address b R q Q :=
  Function.Embedding.trans
    ⟨fun z => Fin.append z.2 (tagCode b ref z.1),by
      intro x y eq
      obtain ⟨a,c⟩ := pieces eq
      exact Prod.ext ((tagCode b ref).injective c) a⟩
    (Staircase.pad room)

def payload (b m p k : ℕ) := wires m p b k (Chunks.Position.cutBits b)

def concrete (b m p k : ℕ) (R : Type) (s : Orientation) :
    Maps b R s (payload b m p k) :=
  fun z => Sweep.TapeMap.concrete s (Nat.le_of_lt_succ z.1.isLt) (Nat.le_add_left _ _)

theorem bits_le (small : b ≤ m) : sizeBits b ≤ sizeBits m :=
  Nat.add_le_add_left (Layout.ceilLog_le_iff.mpr
    ((Nat.add_le_add_right small 1).trans (Layout.ceilLog_cover _))) _

theorem fixed_le (big : M ≤ b) (small : b ≤ m) (p h : ℕ) :
    Chunks.Position.cutBits b + tagBits b h ≤ h + 19*storage m p b := by
  have h0 : 1 ≤ b := le_trans (by decide : 1 ≤ M) big
  have h2 : sizeBits b ≤ (sizeBits m+p)^6 := (bits_le small).trans <|
    (Nat.le_add_right _ _).trans (Nat.le_self_pow (by decide) _)
  have a := Nat.le_mul_of_pos_left (sizeBits b) h0
  have v : Chunks.Position.cutBits b = 6*(b*sizeBits b) := by
    unfold Chunks.Position.cutBits Chunks.Binary.width
    ring
  have u := file_le big
  unfold tagBits storage
  linarith only [v,u,a,Nat.mul_le_mul_left b h2]

end Fourier.Staircase.Transform
