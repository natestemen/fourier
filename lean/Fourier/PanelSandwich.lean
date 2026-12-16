import Fourier.PanelMatrix

/-!
# Two open rectangles joined by the compressed central exchange

The two rectangles have the same column capacities and permuted row
capacities. Their seams are independent variables. A nonzero coefficient
forces the full virtual chain to agree. Every surviving matrix element
has just the Young exchange on the image and the virtual root overlap.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {r q n k N : ℕ} {Z : Plan r}

structure Exchanged (g h : Geometry) (Z : Plan r) (q : ℕ) : Prop where
  old : h.right.card = g.right.card
  initial : h.left.card = g.left.card
  rows : ∀ i : Fin r, h.capacity (row (Z.perm i).val) = g.capacity (row i.val)
  cols : ∀ i < q, h.capacity (col i) = g.capacity (col i)

namespace Exchanged

variable (E : Exchanged g h Z q)

include E in
theorem ranks (j : ℕ) (hj : j ≤ q) : h.rank j = g.rank j := by
  induction j with
  | zero => exact E.initial
  | succ j ih => rw [rank,rank,ih (by omega),E.cols j hj]

include E in
theorem rest_eq : h.rest q 0 = g.rest q 0 := by
  rw [rest,rest,E.ranks _ le_rfl,E.ranks _ (Nat.zero_le q)]

include E in
theorem total_eq : Seam.total h q = Seam.total g q :=
  congrArg₂ (· + ·) (E.ranks _ (Nat.zero_le q)) E.rest_eq

end Exchanged

namespace Seam

variable (x : g.Seam r q q)

def imageAt (e : total g q = N) : Series N r where
  g := g
  D := x.imageSeries.D
  valid := x.imageSeries.valid
  finish := x.imageSeries.finish.trans e

def virtualAt (e : total g q = N) : Series N q where
  g := g.byColumn
  D := x.shape
  valid := x.virtualSeries.valid
  finish := x.virtualSeries.finish.trans e

def inverseAt (en : g.rank 0 = n) (ek : g.rest q 0 = k) (s : g.Opposite r q) (z w : Root) :
    Young.Cut.Space n k := by
  subst n k
  exact x.inverseState s z w

theorem inverseAt_eq (en : g.rank 0 = n) (ek : g.rest q 0 = k) (s : g.Opposite r q)
    (z w : Root) (e : total g q = n+k) :
    x.inverseAt en ek s z w =
      Young.Cut.reverse n k ((x.imageAt e).pair (x.virtualAt e) z w) := by
  subst n k
  exact x.inverse_eq s z w

variable (y : h.Seam r q q) (E : Exchanged g h Z q)

theorem common_cuts (j : ℕ) (hj : j ≤ q) :
    x.virtualSeries.cut j = (y.virtualAt E.total_eq).cut j :=
  (x.rank_at hj).trans ((y.rank_at hj).trans (E.ranks _ hj)).symm

theorem old_cut : x.imageSeries.cut 0 = (y.imageAt E.total_eq).cut 0 := by
  change (x.shape (r-0+q)).card = (y.shape (r-0+q)).card
  rw [Nat.sub_zero,x.end_shape _ le_rfl,y.end_shape _ le_rfl,E.old]

theorem lengths (i : Fin r) :
    (y.imageAt E.total_eq).amount (Z.perm i).val = x.imageSeries.amount i.val :=
  (y.public_size (Z.perm i)).trans ((E.rows i).trans (x.public_size i).symm)

theorem sandwich (s : g.Opposite r q) (t : h.Opposite r q)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (z w z' w' : Root) :
    let F := x.pendingColors
    let X := x.imageSeries
    let D := X.transported Z
    let Y := y.imageAt E.total_eq
    let V := x.virtualSeries
    (∑ T : F.Record D, ∑ l, conj (F.compress D
        (y.inverseAt (E.ranks _ (Nat.zero_le q)) E.rest_eq t z' w') T l) *
      F.central (X.alignment Z).bands (X.order Z)
        (F.compress X.labels (x.inverseState s z w)) T l) =
      if ∀ i ≤ q, x.shape i = y.shape i then
        (∑ U : Tableau V.top,
          conj (Y.wave z' U) * X.moved (X.physical Z).perm z ⟨V.top,U⟩) *
            rootDot g.left w' w
      else 0 := by
  rw [x.inverse_eq,y.inverseAt_eq _ _ _ _ _ E.total_eq]
  have result := x.imageSeries.projected (y.imageAt E.total_eq) x.virtualSeries
    (y.virtualAt E.total_eq) Z x.virtual_start (x.old_cut y E) (x.lengths y E) pos pos' neg neg'
    (x.common_cuts y E) z w z' w'
  have base : x.virtualSeries.D 0 = g.left := x.start
  rw [base] at result
  exact result

end Seam
end Fourier.RectangleSchedule.Geometry
