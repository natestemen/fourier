import Fourier.OpenHistory
import Fourier.SeamSweep

/-!
# Moving both tableau chains across an open column

An initial vector on each of the two outer endpoints can be specified
independently. The right vector stays at the old prefix and the left
vector is pulled back through the incoming strip. The lift is computed
before the sweep and is common to all legal resulting sectors.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Strip Young Young.StripSeed DiagramWindow Edge
variable {g : Geometry} {r q j m n : ℕ}

def rooted (g : Geometry) (F G : ℕ → YoungDiagram) (r j : ℕ) (z w : Root)
    {n : ℕ} (l : Label n) : ℂ :=
  (g.rowWave F r l.2.1 * origin z l.2.1 (F 0).card) *
    (g.colWave G j l.2.2 * origin w l.2.2 g.left.card)

namespace ColumnStart

variable {x : g.ColumnStart r q j} {y : g.ColumnEnd r q j}
  (signs : g.Opposite r q) (hj : j < q) (w : Root)

theorem col_root (eq : Unchanged r (column r j) x y) {B : Shape (x.count r)}
    (Z : Tableau B) (tip : B.val = y.emitted r) :
    g.colWave y.shape (j+1) Z * origin w Z g.left.card =
      ∑ Q : Tableau (x.oldShape r), (g.colWave x.shape j Q * origin w Q g.left.card) *
        (Young.Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) := by
  rw [colWave_next signs hj eq Z tip,Finset.sum_mul]
  refine Finset.sum_congr rfl fun Q _ => ?_
  have le : g.left.card ≤ (x.old r).card := by
    rw [x.rank_eq hj]
    exact g.rank_mono (Nat.zero_le j)
  unfold Young.Cut.rightAt
  split
  next v =>
    by_cases nz : vector v (x.length_eq signs hj) Q Z = 0
    · simp [nz]
    unfold origin
    rw [prefix_address v (x.length_eq signs hj) nz le]
    ring
  · simp

variable (x) (u : x.Corner)

def send : Young.Cut.Space (x.old r).card (g.capacity (col j)) :=
  fun b l => g.rooted x.old x.shape r j (x.transfer signs hj u b) w l

theorem send_eq :
    x.send signs hj w u =
      ∑ Q : Tableau (x.oldShape r), (g.colWave x.shape j Q * origin w Q g.left.card) •
        openInput signs hj Q u := by
  funext b l
  obtain ⟨A,Y,Z⟩ := l
  simp only [send,rooted,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    openInput_factor x signs hj u]
  by_cases he : A = x.oldShape r
  · subst A
    simp [Young.Cut.atRight]
    ring
  · have hn : A.val ≠ x.old r := fun e => he (Subtype.ext e)
    simp [Young.Cut.atRight,he,rowWave_other g x.old r Y hn]

theorem open_pair_sweep (z : Root) (loaded : x.Loaded u)
    (eval : ∀ T : Tableau x.liveShape, u.eval (g.sign (col j)) T = z x.live.card ⟨_,T⟩)
    (l : x.terminal) :
    Young.Cut.sweepAt (x.length_eq signs hj) (x.send signs hj w u) l =
      ∑ y : g.ColumnEnd r q j,
        columnMap signs hj (Pi.single x 1) y * g.rooted y.emitted y.shape r (j+1) z w l := by
  obtain ⟨B,Y,Z⟩ := l
  rw [send_eq,Young.Cut.sweepAt_sum]
  let p := x.path signs hj r le_rfl
  have act (Q : Tableau (x.oldShape r)) :
      Young.Cut.sweepAt (x.length_eq signs hj) (openInput signs hj Q u) ⟨B,Y,Z⟩ =
        (Young.Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
          ((∑ y : g.ColumnEnd r q j, (if x.Reads y Y then p.emitted Y else 0) *
            columnMap signs hj (Pi.single x 1) y) * z x.live.card (SignedInduction.take Y p.grows)) :=
    open_expr signs hj Q u loaded (z _) eval Y Z
  simp_rw [act, ← mul_assoc]
  rw [← Finset.sum_mul, ← Finset.sum_mul, Finset.mul_sum,Finset.sum_mul]
  refine Finset.sum_congr rfl fun y _ => ?_
  by_cases nz : columnMap signs hj (Pi.single x 1) y = 0
  · simp [nz]
  have eq := column_support signs hj nz
  rw [rooted,rowWave_eq signs hj eq,← eq.first,origin_eq z Y p.grows]
  by_cases hy : x.Reads y Y
  · rw [col_root signs hj w eq Z hy.tip,if_pos hy]
    unfold p
    ring
  · simp [hy]

end ColumnStart
end Fourier.RectangleSchedule.Geometry
