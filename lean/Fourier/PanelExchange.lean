import Fourier.PanelActive
import Fourier.PanelUnitary
import Fourier.PanelRectangle

/-!
# Whole horizontal run lists at the virtual cut

The data needed to invoke the mixed panel theorem are obtained directly
from an open rectangle and a stable exchange of run indices. The proof
covers empty strips, a nonempty old image prefix and arbitrary incoming
tableau superpositions.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Series

variable {N r : ℕ} (X : Series N r) (Z : Plan r)

def transported := Aligned.routed (X.physical Z) (X.columns Z) X.labels
def order := Aligned.reorder (X.physical Z) (X.columns Z) X.labels

theorem names_run (i : Fin r) :
    (X.order Z).names (i.natAdd (X.cut 0)) = (Z.perm i).natAdd (X.cut 0) := by
  change (X.columns Z).perm _ = _
  apply Fin.ext
  rw [Fin.val_natAdd,Plan.at_slot,Plan.at_slot,Fin.val_natAdd]
  have := Z.ab
  have := Z.bc
  simp only [columns,Plan.x,Plan.y]
  split_ifs <;> omega

theorem names_prefix (i : Fin (X.cut 0)) :
    (X.order Z).names (i.castAdd r) = i.castAdd r := X.old_fixed Z i

theorem ordered_output : Monotone (X.transported Z) :=
  (X.alignment Z).monotone X.labels_mono

theorem move_column {n k : ℕ} {ι : Type} (F : Colors n k ι) (Y : Series (n+k) r)
    (T : F.Record Y.labels) (i : Fin r) :
    (F.reindex (Y.order Z) T).val ((Z.perm i).natAdd (Y.cut 0)) = F.column Y T i := by
  rw [← Y.names_run Z i,F.reindex_val]
  rfl

end Fourier.Young.Cut.Panel.Series

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g : Geometry} {r q : ℕ} (x : g.Seam r q q)

theorem public_size (i : Fin r) : x.imageSeries.amount i.val = g.capacity (row i.val) := by
  have e := (x.link _ _ (seam_row q q i.isLt)).2
  rw [show r-(i.val+1)+q+1 = r-i.val+q by omega] at e
  have quiet : hits x.bits (row i.val) = 0 := by simp [hits,pending,remainingColumns]
  rw [quiet,add_zero] at e
  change (x.shape (r-(i.val+1)+q)).card - (x.shape (r-i.val+q)).card = _
  rw [e,Nat.add_sub_cancel_left]

theorem public_multiplicity (i : Fin q) :
    x.pendingColors.length i = g.capacity (col i.val) := by
  change (x.shape (i.val+1)).card - (x.shape i.val).card = _
  rw [(x.completed i.isLt).2,Nat.add_sub_cancel_left]

variable (Z : Plan r) (z w : Root)
  (pos : ∀ i < r, g.sign (row i) = .horizontal)
  (neg : ∀ j < q, g.sign (col j) = .vertical)

def positiveNegative : g.Opposite r q := by
  intro i hi j hj
  rw [pos i hi,neg j hj]
  rfl

/-- One inverse open rectangle followed by the central exchange and
the forward physical suffix, with all run maps chosen canonically. -/
theorem whole_lists (signs : g.Opposite r q)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical) :
    let F := x.pendingColors
    let X := x.imageSeries
    Young.Cut.suffix (g.rank 0) (g.rest q 0)
      (F.write (X.transported Z) (F.central (X.alignment Z).bands (X.order Z)
        (F.compress X.labels (x.inverseState signs z w)))) =
      x.virtualSeries.seed w (X.moved (X.physical Z).perm z) :=
  x.from_open signs z w x.imageSeries.labels_within (x.imageSeries.ordered_output Z)
    pos neg (x.imageSeries.alignment Z).bands (x.imageSeries.order Z)

end Fourier.RectangleSchedule.Geometry.Seam
