import Fourier.BenesPanel

/-!
# Both signed central circuits with explicit network actions

The same implementation certificate works in both gauges. In
particular the parity from the hit table and both vertical gauge
corrections are still present after substituting the network.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge Benes

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (t : h.Opposite r q) (T : Fill h.right) (w : Root)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (unit : rootDot h.left w w = 1)

include left right pos pos' neg neg' unit in
theorem routed_circuit (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      F.network (X.alignment Z).bands (X.order Z) stable
        (F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      rectangle t v = x.output E T := by
  dsimp only
  rw [Colors.network_eq _ _ _ _ stable_perm]
  exact x.circuit E t T w left right pos pos' neg neg' unit s v

include left right pos pos' neg neg' unit in
theorem routed_vertical (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      x.exchangeSign Z • F.network (X.alignment Z).bands (X.order Z) stable
        (x.chainSign • F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      returnGauge (rectangle t v) = x.verticalOutput T Z := by
  dsimp only
  rw [Colors.network_eq _ _ _ _ stable_perm]
  exact x.vertical_circuit E t T w left right pos pos' neg neg' unit s v

end Fourier.RectangleSchedule.Geometry.Seam
