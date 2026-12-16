import Fourier.SecondaryRibbonProgram
import Fourier.BenesPanelCircuit

/-!
# Grouped routing of the actual central intervals

For each hit table the two active lists are independently split
into secondary chunks. The shapes may depend on that table. For
every choice of their saved values, the network of consecutive
mixed-run exchanges has the same action on the first Young index.
The hit-table sign, both gauge changes and the second index are
unaffected. Saving and restoring the carrier indices is accounted
for by the public schedule, separately from this permutation law.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Colors
open Secondary Layout Benes

variable {n k b : ℕ} {ι R S : Type} (F : Colors n k ι) [Fintype ι]
    {L : Fin (n+k) → R} {D : Fin (n+k) → S} {P : Plan (n+k)}
    (G : Bands L P) (u' : Reorder L D P.perm)

abbrev Saved (b : ℕ) := ∀ T : F.Record L, Shapes (F.activePlan G T) (u b) (J (t b))

def grouped (A : F.Saved G b) (v : F.Record L → Label n → ℂ) (U : F.Record D) :=
  let T := (F.reindex u').symm U
  let p := mixedProgram (A T) (t b)
  ((-1 : ℂ) ^ F.parity G T) • p.onFirst (v T)

theorem grouped_eq (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b) (A : F.Saved G b) :
    F.grouped G u' A = F.central G u' := by
  funext v U
  let T := (F.reindex u').symm U
  obtain ⟨hx,hy⟩ := F.active_bound G T
  rw [grouped,Program.first_eq,(mixed_actual sch (hx.trans x) (hy.trans y) (A T)).1]
  rfl

end Fourier.Young.Cut.Panel.Colors

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r b : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (t : h.Opposite r q) (T : Fill h.right) (w : Root)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (unit : rootDot h.left w w = 1)
    (sch : Layout.Schedule b)
    (capX : (x.imageSeries.physical Z).x ≤ Layout.w b)
    (capY : (x.imageSeries.physical Z).y ≤ Layout.w b)

include left right pos pos' neg neg' unit sch capX capY in
theorem grouped_circuit (s : g.Opposite r q) (v : h.OpenInput r q → ℂ)
    (A : x.pendingColors.Saved (x.imageSeries.alignment Z).bands b) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      F.grouped (X.alignment Z).bands (X.order Z) A
        (F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      rectangle t v = x.output E T := by
  dsimp only
  rw [Colors.grouped_eq _ _ _ sch capX capY]
  exact x.circuit E t T w left right pos pos' neg neg' unit s v

include left right pos pos' neg neg' unit sch capX capY in
theorem grouped_vertical (s : g.Opposite r q) (v : h.OpenInput r q → ℂ)
    (A : x.pendingColors.Saved (x.imageSeries.alignment Z).bands b) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      x.exchangeSign Z • F.grouped (X.alignment Z).bands (X.order Z) A
        (x.chainSign • F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      returnGauge (rectangle t v) = x.verticalOutput T Z := by
  dsimp only
  rw [Colors.grouped_eq _ _ _ sch capX capY]
  exact x.vertical_circuit E t T w left right pos pos' neg neg' unit s v

end Fourier.RectangleSchedule.Geometry.Seam
