import Fourier.StaircaseSweepResource
import Fourier.StaircaseSweepRegionCircuit

/-!
# Placing the moving sweep in the regional error estimate

The old and new encodings agree across the segment decomposition.
All segments share the same precision budget, even when their exterior
diagrams and occupied degrees differ. The direct sum is an error
statement. A shared implementation still has to realize its action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT CliffordT.Synthesis Profile Strip Particle.Tagged Exchange.OpenRun

variable {N p t b m n j k : ℕ} {s : Orientation}
    {W : Tile n} {A : W.Shapes} {d : Orientation}
    {fit : n ≤ b} {large : b ≤ 2*N}

theorem fits (N p t b j k : ℕ) : data (allocation N p t b) ≤ capacity N p t b j k := by
  let a := allocation N p t b
  have e : data a ≤ Cauchy.Compact.work a := (Cauchy.Deck.capacity a).trans (Cauchy.Compact.room a)
  refine e.trans (le_trans ?_ (reserve N p b j k (Port.Lists.count N p t b)))
  exact (((((Nat.le_add_right _ _).trans (Nat.le_add_right _ _)).trans
    (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _)).trans (Nat.le_add_right _ _))

def beginError (N p t b : ℕ) (w : Meeting) := 3*(w.letters:ℝ)*tol (allocation N p t b).r
def endError (N p t b : ℕ) (w : Meeting) := (w.letters:ℝ)*tol (allocation N p t b).r

theorem budget_le (W : Tile n) (A : W.Shapes) (d : Orientation) (N p t b : ℕ) :
    W.errorBudget A d N p t b (beginError N p t b (W.meeting A d))
      (endError N p t b (W.meeting A d)) ≤
      (((W.meeting A d).letters+(W.meeting A d).cells:ℕ):ℝ)*tol (localBits N p t) := by
  unfold Tile.errorBudget beginError endError
  apply le_trans _ (slot_rate N p t (W.meeting A d).letters (W.meeting A d).cells)
  exact le_of_eq (by change _ = _ * tol (allocation N p t b).r; ring)

variable (K : Routine) {room : externalBits N p t b ≤ Site.fullSize b m}
    {P : Processor b N p t m} {B : Alphabet P}

set_option maxHeartbeats 1600000 in
def segment (c : W.Segment s)
    (D : Adapter W (W.view c) A d (W.roots (W.view c)) fit large room)
    (J : Journey B (W.mixed (W.view c) A d)) :
    W.Section A d fit large room c (beginError N p t b (W.meeting A d))
      (endError N p t b (W.meeting A d)) where
  gates := compiled K D J
  close h := by
    unfold Tile.errorBudget beginError endError compiled
    exact Tile.Assembly.through (W := W) (A := A) (Y := W.view c) (d := d)
      (z := W.roots (W.view c)) (fit := fit) (large := large) (room := room)
      (D.old.pulse K).gates J.grid.executed (D.new.pulse K).gates
      (D.old.forward K J.room) J.rectangle (D.new.forward K) h

variable (ht : t ≤ (N+1)^j) (T : Port.Lists.Format N p t b)
    (F : ∀ c : W.Segment s, Programs W (W.view c) A d (W.roots (W.view c)) fit large p t k)
    (J : ∀ c : W.Segment s, Journey
      (widen (reserve N p b j k (Port.Lists.count N p t b)) (Port.Lists.labels large K T))
      (W.mixed (W.view c) A d))

def sections :
    W.Sections A d fit large (fits N p t b j k) (outside N p t b j k (Port.Lists.count N p t b))
      s (beginError N p t b (W.meeting A d)) (endError N p t b (W.meeting A d)) :=
  fun c => segment K c ((F c).install _ ht) (J c)

theorem joint {v : W.Source s} (ok : W.AllLines A s d v) :
    dist ((sections K ht T F J).apply
      (W.leftSide d fit large (outside N p t b j k (Port.Lists.count N p t b)) v))
      (W.rightSide d fit large (outside N p t b j k (Port.Lists.count N p t b))
        (W.ordinary s v)) ≤
        (((W.meeting A d).letters + (W.meeting A d).cells:ℕ):ℝ) *
          tol (localBits N p t) * amplitudeNorm v := by
  have l : 0 ≤ beginError N p t b (W.meeting A d) :=
    mul_nonneg (by positivity) (tol_nonneg _)
  have r : 0 ≤ endError N p t b (W.meeting A d) :=
    mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  exact ((sections K ht T F J).close l r ok).trans
    (mul_le_mul_of_nonneg_right (budget_le W A d N p t b) (Real.sqrt_nonneg _))

end Fourier.Staircase.Sweep.Mobile
