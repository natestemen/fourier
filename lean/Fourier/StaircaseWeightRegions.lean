import Fourier.StaircaseWeightSigns
import Fourier.StaircaseWeightLabels

/-!
# Substituting signed sweeps in the two staircase regions

It suffices to agree with the ordinary sweep on simultaneous eigenspaces
of all current runs. The sets of runs on the two sides of the pivot differ.
No correctness hypothesis on a run of an unselected shape is needed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Contents Contents.Reading Young Carrier.Circuit Strip Bands

variable {n b : ℕ} {X : Type}

def Signed (m : File n b) (d : Bands.Bank.Directions (Key b))
    (E : Bands.Bank.CutFamily (count (b := b) n) X) (v : X → ℂ) : Prop :=
  (∀ p, m p = none → v = 0) ∧
  ∀ (p : Key b) (a : Index (count n p)), m p = some a →
    ∀ j < ranks (b/M), ∀ i (g : GroupN (Reading.length (d p j) (diagram a.1 j).val i)),
      E p a.1 j ((Reading.run (d p j) (diagram a.1 j) i).embed g) v =
        ((d p j).character g : ℂ) • v

def orig (n b : ℕ) : Bands.Bank.CutFamily (count (b := b) n) (GroupN n) :=
  fun p A => intervalAction A (incoming n b p)

def atFile (s : Orientation) (m : File n b) :
    Bands.Bank.CutFamily (count (b := b) n) ((branch m).State s) :=
  fun p => (branch m).atBand s (embed n false p) (embed n true p)

def loaded (d : Bands.Bank.Directions (Key b)) (m : File n b) (v : GroupN n → ℂ) :=
  Bands.Bank.saveAll (b/M) (incoming n b) d (ids b) v m

def exchange (s : Orientation) (m : File n b) :=
  Bands.Bank.pivotAll (b/M) (atFile s m) before after (ids b) m

theorem loaded_signed (d : Bands.Bank.Directions (Key b)) (m : File n b) (v : GroupN n → ℂ) :
    Signed m d (orig n b) (loaded d m v) :=
  ⟨fun p => Bands.Bank.missing d (b/M) law m v p (ids b) (all p),fun p a ha _ hj =>
    Bands.Bank.signed d (b/M) law (independent n b) (ids b) (once b) m v p (all p) a ha hj⟩

theorem exchanged (s : Orientation) (m : File n b) (v : GroupN n → ℂ) :
    exchange s m ((branch m).left s (loaded before m v)) =
      (branch m).left s (loaded after m v) := by
  have sel : ∀ i ∈ ids b, Selected (b/M) (incoming n b i) (atFile s m i)
      ((branch m).left s).toLinearMap (m i) :=
    fun i _ a _ => (branch m).atBand_across s (embed n false i) (embed n true i) (b/M) a.1
  exact Bands.Bank.pivot_all before after (fun _ => min_le_left _ _) law
    (independent n b) (ids b) (once b) m sel v

theorem exchanged_signed (s : Orientation) (m : File n b) (v : GroupN n → ℂ) :
    Signed m after (atFile s m) (exchange s m ((branch m).left s (loaded before m v))) := by
  rw [exchanged]
  have h := loaded_signed after m v
  constructor
  · intro p ha
    rw [h.1 p ha,map_zero]
  intro p a ha j hj i g
  apply ((branch m).atBand_across s (embed n false p) (embed n true p) (b/M) a.1 j hj
    ((Reading.run (after p j) (diagram a.1 j) i).embed g) (loaded after m v)).trans
  exact (congrArg ((branch m).left s) (h.2 p a ha j hj i g)).trans (map_smul _ _ _)

/-- Correctness interface for replacing the two regions independently.
The first includes the sorting relabelings, the second the output undoings. -/
structure Regions (n b : ℕ) (s : Orientation) where
  left (m : File n b) : (GroupN n → ℂ) →ₗ[ℂ] ((branch m).State s → ℂ)
  right (m : File n b) : ((branch m).State s → ℂ) →ₗ[ℂ] (Label n → ℂ)
  first : ∀ m z, Signed m before (orig n b) z → left m z = (branch m).left s z
  last : ∀ m z, Signed m after (atFile s m) z → right m z = (branch m).right s z

namespace Regions
variable {s : Orientation} (R : Regions n b s)

def execute (v : GroupN n → ℂ) :=
  Bands.Bank.restoreAll (b/M) (outgoing n b) after (ids b)
    (fun m => R.right m (exchange s m (R.left m (loaded before m v))))

theorem correct (v : GroupN n → ℂ) :
    R.execute v = put (Contents.Reading.Bank.blank _) (fourier n v) := by
  apply Eq.trans _ (ordinary_fourier b s v)
  apply congrArg (Bands.Bank.restoreAll (b/M) (outgoing n b) after (ids b))
  funext m
  rw [R.first _ _ (loaded_signed before m v),R.last _ _ (exchanged_signed s m v)]
  rfl

end Regions
end Fourier.Staircase.Cut.Axes
