import Fourier.PieriSeed
import Fourier.PieriWeights

/-!
# Horizontal Pieri entries in physical coordinates

The horizontal reference list is sorted in negated contents. After
applying the physical-coordinate map, reindex both products directly
by the cells of the intervening skew diagram.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip DiagramWindow PieriDetour PieriWeights PieriMove

variable {A B C : YoungDiagram} {a b : Cell} {m n h : ℕ}

theorem horizontal_row (v : Valid .horizontal A B) (len : B.card = A.card + h)
    (C : YoungDiagram) (b : Cell) :
    alpha B C * Orientation.horizontal.lastNumerator (v.labels len) (code .horizontal b) =
      rowWeight A B C b := by
  unfold Orientation.lastNumerator rowWeight
  rw [physical, Orientation.phase, one_pow, one_mul, v.prod_labels len
    (fun x => Real.sqrt (1 + 1 / (content b - Orientation.horizontal.physical x)))]
  simp only [physical]

theorem horizontal_col (v : Valid .horizontal A B) (len : B.card = A.card + h)
    (C : YoungDiagram) (a : Cell) :
    Orientation.horizontal.phase ^ h * (alpha C A)⁻¹ *
      Orientation.horizontal.firstNumerator (v.labels len) (code .horizontal a) =
      colWeight C A B a := by
  unfold Orientation.firstNumerator colWeight
  simp only [physical, Orientation.phase, one_pow, one_mul]
  rw [v.prod_labels len
    (fun x => Real.sqrt (1 - 1 / (content a - Orientation.horizontal.physical x)))]
  simp only [physical]

variable {κ : Shape m} {ν : Shape n} {μ : Shape (n+1)}

/-- The normalized star matrix element is exactly the physical row weight. -/
theorem horizontal_star (w : Horizontal κ.val μ.val) (incl : κ.val ≤ ν.val)
    (edge : Adds ν.val μ.val b) (len : n = m + h) (T : Tableau κ) :
    let v := Valid.sub (s := .horizontal) w le_rfl edge.le incl
    normalization κ.val μ.val / normalization κ.val ν.val *
      (lifted v len T edge ⬝ᵥ vector (s := .horizontal) w (show n + 1 = m + (h+1) by omega) T) =
      rowWeight κ.val ν.val μ.val b := by
  exact (StripSeed.star (s := .horizontal) w incl edge len T).trans
    (horizontal_row _ _ μ.val b)

variable {L : Shape (m+1)}

/-- The normalized active matrix element is the Cauchy entry with the
two physical weights, in the signed basis determined by the tableaux. -/
theorem horizontal_active (v : Horizontal κ.val ν.val) (w : Horizontal L.val μ.val)
    (old : Adds κ.val L.val a) (incl : L.val ≤ ν.val) (edge : Adds ν.val μ.val b)
    (len : n = m + (h+1)) (T : Tableau κ) :
    normalization L.val μ.val / normalization κ.val ν.val *
      K μ ⟨m,by omega⟩ (lifted (s := .horizontal) v len T edge)
        (vector (s := .horizontal) w (show n + 1 = m + 1 + (h+1) by omega) (addLast old.le T)) =
      rowWeight L.val ν.val μ.val b * colWeight κ.val L.val ν.val a /
        (content b - content a) := by
  rw [active (s := .horizontal) v w old incl edge len T]
  rw [horizontal_row, horizontal_col]

end Fourier.Young.StripSeed
