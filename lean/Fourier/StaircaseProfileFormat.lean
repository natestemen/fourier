import Fourier.StaircaseProfileBridge
import Fourier.StaircaseProfileMenus
import Fourier.StaircaseProfileOld

/-!
# Live fields of the remaining classical layout changes

The permutation formatter sees the digit and header banks and the
cut tag. The two final formatters see exactly the signed content
tapes and their tags. All strip sampler and permutation scratch is zero.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Format
open CliffordT Sweep Peel Strip Wire

variable {N p t b m n q : ℕ}

private theorem extend {a b r : ℕ} (e : a+r=b) (x : Bits a) (v : Bits r) :
    append e v x = (Equiv.arrowCongr (finCongr e) (Equiv.refl Bool)) (Fin.append x v) := by
  subst b
  rfl

def ordinary (room : externalBits N p t b ≤ Site.fullSize b m) :=
  (Field.identity _).expand room

theorem ordinary_at (room : externalBits N p t b ≤ Site.fullSize b m)
    (x : Bits (externalBits N p t b)) :
    (ordinary room).code x = Staircase.pad room x := by
  rw [ordinary,Field.expand,Field.addZeros_code,extend];rfl

theorem ordinary_cost (room : externalBits N p t b ≤ Site.fullSize b m) :
    (ordinary room).cost = 0 := by simp [ordinary]

abbrev tapeWidth (N p t b q : ℕ) := Tape.front q (2*b) (allocation N p t b).d

def tapeBase (N p t b q : ℕ) :=
  let a := allocation N p t b
  let base := Field.identity (tapeWidth N p t b q)
  let pref := (base.post (blank 2)).post (blank (Record.side (Track.cap b) a.d))
  let recBits := pref.post (blank (Record.side (Track.cap b) a.d))
  let inside := (recBits.post (blank (Device.extent a))).post (blank (plan a).d)
  inside.scratch (Sample.work a)

theorem tapeBase_at (x : Bits q) (w : page N p t b) :
    ket ((tapeBase N p t b q).code (Tape.header (a := allocation N p t b) x w)) = neutral x w := by
  simp only [tapeBase,Field.scratch_ket,Field.post,Field.identity,neutral,Device.frame]

def fixed (N p t b q : ℕ) : Field (tapeWidth N p t b q) (space N p t b q (2*b)) :=
  tapeBase N p t b q

theorem fixed_at (x : Bits q) (w : page N p t b) :
    ket ((fixed N p t b q).code (Tape.header (a := allocation N p t b) x w)) = neutral x w :=
  tapeBase_at x w

theorem fixed_cost (N p t b q : ℕ) : (fixed N p t b q).cost = 0 := by
  change (tapeBase N p t b q).cost = 0
  simp [tapeBase]

def tape (fit : Fits N p t b q m) :=
  (fixed N p t b q).expand (Q := Site.fullSize b m) fit

theorem tape_at (fit : Fits N p t b q m) (x : Bits q) (w : page N p t b) :
    ket ((tape fit).code (Tape.header (a := allocation N p t b) x w)) = stage fit x w := by
  rw [tape,Field.expand_ket,fixed_at]
  rfl

theorem tape_cost (fit : Fits N p t b q m) : (tape fit).cost = 0 := by
  apply ((fixed N p t b q).expand_cost (Q := Site.fullSize b m) fit).trans
  exact fixed_cost _ _ _ _ _

abbrev raw (N b : ℕ) := Factor.size (sizeBits N) (2*b) (tagWidth b)

def radix (fit : radixWidth N p t b ≤ Site.fullSize b m) :=
  ((Field.identity (raw N b)).scratch (Digit.scratch (sizeBits N+2) (allocation N p t b).r)).expand fit

theorem radix_cost (fit : radixWidth N p t b ≤ Site.fullSize b m) : (radix fit).cost = 0 := by
  apply (((Field.identity (raw N b)).scratch
    (Digit.scratch (sizeBits N+2) (allocation N p t b).r)).expand_cost fit).trans
  simp

theorem radix_at (fit : radixWidth N p t b ≤ Site.fullSize b m)
    (x z : Factor.Fields (sizeBits N) (2*b)) (tag : Bits (tagWidth b)) :
    ket ((radix fit).code (Factor.data x z tag)) =
      padded fit (blank _) (Factor.state (allocation N p t b).r x z tag) := by
  let F := Field.identity (raw N b)
  let k := Digit.scratch (sizeBits N+2) (allocation N p t b).r
  exact ((F.scratch k).expand_ket fit (Factor.data x z tag)).trans
    (congrArg (padded fit (blank _)) (F.scratch_ket k (Factor.data x z tag)))

variable (fit : Fits N p t b q m) (room : externalBits N p t b ≤ Site.fullSize b m)
    (B : Bridge (tapeWidth N p t b q) (externalBits N p t b) (Site.fullSize b m))

def print := B.gates (tape fit) (ordinary room)

theorem print_price : (print fit room B).length ≤ B.cost := by
  apply (B.price _ _).trans
  rw [tape_cost,ordinary_cost,zero_add,add_zero]

theorem print_at (x : Bits q) (w : page N p t b) (y : Bits (externalBits N p t b))
    (ok : B.Links (Tape.header (a := allocation N p t b) x w) y) :
    eval (print fit room B) (stage fit x w) = ket (Staircase.pad room y) := by
  rw [← tape_at,← ordinary_at]
  exact B.action _ _ ok

end Fourier.Staircase.Profile.Format
