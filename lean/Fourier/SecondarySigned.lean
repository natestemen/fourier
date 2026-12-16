import Fourier.SecondaryStore
import Fourier.SecondaryCentral

/-!
# Closing the central circuit with clean carrier banks

No shape parameters are supplied to the action. They arise from
the two lists of chunk saves, and every auxiliary amplitude away
from the all-blank memory cancels before the table is moved on.
Both gauge conventions use this same operation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Colors
open Secondary Secondary.Chunks Layout Carrier.Circuit Contents.Reading.Bank

variable {n k b : ℕ} {ι R S : Type} (F : Colors n k ι) [Fintype ι]
    {L : Fin (n+k) → R} {D : Fin (n+k) → S} {P : Plan (n+k)}
    (G : Bands L P) (u' : Reorder L D P.perm)

def withMemory (b : ℕ) (v : F.Record L → Label n → ℂ) (U : F.Record D) :=
  let T := (F.reindex u').symm U
  Chunks.circuit (onLabel n) (F.activePlan G T) (u b) (t b) (J (t b))
    (((-1 : ℂ) ^ F.parity G T) • v T)

def closed (b : ℕ) (v : F.Record L → Label n → ℂ) (U : F.Record D) :=
  F.withMemory G u' b v U (blank _)

theorem memory_clean (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (v : F.Record L → Label n → ℂ) (U : F.Record D) :
    F.withMemory G u' b v U = put (blank _) (F.central G u' v U) := by
  let T := (F.reindex u').symm U
  obtain ⟨hx,hy⟩ := F.active_bound G T
  rw [withMemory,label_clean sch (hx.trans x) (hy.trans y),central]
  apply congrArg (put _)
  exact (onLabel n (F.activePlan G T).perm).map_smul _ _

theorem closed_eq (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b) :
    F.closed G u' b = F.central G u' := by
  funext v U
  rw [closed,F.memory_clean G u' sch x y,put,if_pos rfl]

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
theorem closed_circuit (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      F.closed (X.alignment Z).bands (X.order Z) b
        (F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      rectangle t v = x.output E T := by
  dsimp only
  rw [Colors.closed_eq _ _ _ sch capX capY]
  exact x.circuit E t T w left right pos pos' neg neg' unit s v

include left right pos pos' neg neg' unit sch capX capY in
theorem closed_vertical (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      x.exchangeSign Z • F.closed (X.alignment Z).bands (X.order Z) b
        (x.chainSign • F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      returnGauge (rectangle t v) = x.verticalOutput T Z := by
  dsimp only
  rw [Colors.closed_eq _ _ _ sch capX capY]
  exact x.vertical_circuit E t T w left right pos pos' neg neg' unit s v

end Fourier.RectangleSchedule.Geometry.Seam
