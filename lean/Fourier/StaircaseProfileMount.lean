import Fourier.StaircaseProfileFieldPad
import Fourier.StaircaseProfileSplice

/-!
# The three public field placements

The cut register is identical in all three states. It is moved
between the crossing, strip sampler and radix sampler, with all
inactive scratch wires returned to zero.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Wire
open CliffordT Sweep Peel RectangleSchedule.UnitGrid.Chunks

def suppliedField (b m : ℕ) :=
  ((Field.identity (storeSize b)).post (blank (Binary.width b b))).pre (blank m)

@[simp] theorem supplied_cost (b m : ℕ) : (suppliedField b m).cost = 0 := by
  simp [suppliedField]

namespace Field

variable {n q N p t b m r h Q : ℕ} (F : Field n q)

def tray (N p t b : ℕ) :=
  let a := allocation N p t b
  let f := F.pre (blank (2*b*(a.d+1)))
  let pref := (f.post (blank 2)).post (blank (Record.side (Track.cap b) a.d))
  let recBits := pref.post (blank (Record.side (Track.cap b) a.d))
  let inside := (recBits.post (blank (Device.extent a))).post (blank (plan a).d)
  inside.scratch (Sample.work a)

@[simp] theorem tray_cost (N p t b : ℕ) : (F.tray N p t b).cost = F.cost := by
  simp [tray]

theorem tray_ket (N p t b : ℕ) (x : Bits n) :
    ket ((F.tray N p t b).code x) = neutral (F.code x) (empty N p t b) := by
  have h : Boolean.Bank.flatten (empty N p t b) = blank _ := rfl
  simp only [tray,scratch_ket,post,pre,neutral,Device.frame,Tape.header,h]

def radix (p : ℕ) (z : Factor.Fields r h) : Field n (Factor.wires r h q p) :=
  let f := F.pre (Binary.fields z)
  (f.pre (blank (Factor.front r h))).scratch (Digit.scratch (r+2) p)

theorem radix_cost (p : ℕ) (z : Factor.Fields r h) :
    (F.radix p z).cost ≤ Factor.front r h + F.cost := by
  simp only [radix,scratch_cost,cost_pre,ones_blank,zero_add]
  exact Nat.add_le_add_right (ones_le _) _

theorem radix_ket (p : ℕ) (z : Factor.Fields r h) (x : Bits n) :
    ket ((F.radix p z).code x) = Factor.state p (fun _ => blank _) z (F.code x) := by
  simp only [radix,scratch_ket]
  rfl

end Field
end Fourier.Staircase.Profile.Wire
