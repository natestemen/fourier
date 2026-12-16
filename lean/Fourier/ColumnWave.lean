import Fourier.ColumnAssignment
import Fourier.ColumnSupport

/-!
# Both signed chains at a straight cut

The left coordinate is the active row chain. The right coordinate
contains all completed columns. Summing the exact open-column
calculation over that right chain extends it by precisely one strip,
including its phase. The result holds for all tableau pairs.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents

theorem sweepAt_sum {n k N : ℕ} {ι : Type} [Fintype ι] (e : N = n+k)
    (w : ι → ℂ) (f : ι → Space n k) (l : Label N) :
    sweepAt e (∑ i, w i • f i) l = ∑ i, w i * sweepAt e (f i) l := by
  subst N
  have eq (x : Space n k) : sweepAt (M := n) (r := k) rfl x = fourier (n+k) ((front n k).symm x) := by
    obtain ⟨y,rfl⟩ := (front n k).surjective x
    rw [LinearEquiv.symm_apply_apply]
    exact factorization y
  simp only [eq,map_sum,map_smul,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry
open Contents Strip Young Young.StripSeed DiagramWindow Edge
variable {g : Geometry} {r q j i m n : ℕ} {B : Shape n}

def byColumn (g : Geometry) : Geometry :=
  {g with sign := fun e => match e with
    | row i => g.sign (col i)
    | col i => g.sign (row i)}

def colWave (g : Geometry) (F : ℕ → YoungDiagram) (j : ℕ) (Z : Tableau B) :=
  g.byColumn.rowWave F j Z

theorem wave_congr (g : Geometry) {F G : ℕ → YoungDiagram}
    (he : ∀ t ≤ j, F t = G t) (Z : Tableau B) :
    g.rowWave F j Z = g.rowWave G j Z := by
  induction j generalizing n with
  | zero => rw [rowWave,rowWave,he 0 le_rfl]
  | succ j ih =>
    rw [rowWave,rowWave,he _ le_rfl,he j (Nat.le_succ _)]
    by_cases le : (G j).card ≤ n
    · simp only [dif_pos le, ih (fun t ht => he t (by omega))]
    · rw [dif_neg le,dif_neg le]

namespace ColumnStart

variable {x : g.ColumnStart r q j} {y : g.ColumnEnd r q j}
  (signs : g.Opposite r q) (hj : j < q) (eq : Unchanged r (column r j) x y)

include eq in
theorem colWave_prev (Q : Tableau (x.oldShape r)) :
    g.colWave x.shape j Q = g.colWave y.shape j Q :=
  wave_congr _ (fun t ht => ((unchanged_column x y).mp eq).2 t (Or.inl ht)) _

include eq in
theorem colWave_next {B : Shape (x.count r)} (Z : Tableau B) (tip : B.val = y.emitted r) :
    g.colWave y.shape (j+1) Z =
      ∑ Q : Tableau (x.oldShape r), g.colWave x.shape j Q *
        (Young.Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) := by
  have v : Valid (g.byColumn.sign (row j)) (x.oldShape r).val B.val := by
    change Valid (g.sign (col j)) (x.old r) B.val
    rw [eq.last,tip]
    exact y.completedLink.1
  have he : B.val = y.shape (j+1) := by
    simpa [ColumnEnd.emitted] using tip
  rw [colWave, rowWave_extend g.byColumn y.shape j Z (x.length_eq signs hj) v eq.last he,
    ColumnInput.extend]
  refine Finset.sum_congr rfl fun Q _ => ?_
  change Valid (g.sign (col j)) (x.oldShape r).val B.val at v
  rw [colWave_prev eq, Young.Cut.rightAt, dif_pos v, mul_comm]
  rfl

end ColumnStart

def pairWave (g : Geometry) (F G : ℕ → YoungDiagram) (r j : ℕ) {N : ℕ} (l : Label N) :=
  g.rowWave F r l.2.1 * g.colWave G j l.2.2

namespace ColumnStart
variable (x : g.ColumnStart r q j) (signs : g.Opposite r q) (hj : j < q) (empty : g.right = ⊥)

def feed : Young.Cut.Space (x.old r).card (g.capacity (col j)) :=
  fun b l => x.assignment signs hj b * g.pairWave x.old x.shape r j l

include empty in
theorem feed_eq :
    x.feed signs hj =
      ∑ Q : Tableau (x.oldShape r), g.colWave x.shape j Q • x.launch signs hj Q := by
  funext b l
  rcases l with ⟨A,Y,Z⟩
  simp only [feed,pairWave,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    launch_factor x signs hj empty]
  by_cases he : A = x.oldShape r
  · subst A
    simp [Young.Cut.atRight]
    ring
  · have hn : A.val ≠ x.old r := fun e => he (Subtype.ext e)
    simp [Young.Cut.atRight,he,rowWave_other g x.old r Y hn]

include empty in
theorem pair_sweep (l : x.terminal) :
    Young.Cut.sweepAt (x.length_eq signs hj) (x.feed signs hj) l =
      ∑ y : g.ColumnEnd r q j,
        columnMap signs hj (Pi.single x 1) y * g.pairWave y.emitted y.shape r (j+1) l := by
  rcases l with ⟨B,Y,Z⟩
  rw [feed_eq x signs hj empty,Young.Cut.sweepAt_sum]
  have act (Q : Tableau (x.oldShape r)) :
      Young.Cut.sweepAt (x.length_eq signs hj) (x.launch signs hj Q) ⟨B,Y,Z⟩ =
        (Young.Cut.rightAt (x.length_eq signs hj) (g.sign (col j)) Q Z : ℂ) *
          ∑ y : g.ColumnEnd r q j,
            (if x.Reads y Y then (x.path signs hj r le_rfl).emitted Y else 0) *
              columnMap signs hj (Pi.single x 1) y :=
    expansion signs hj Q empty Y Z
  simp_rw [act, ← mul_assoc]
  rw [← Finset.sum_mul, Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  by_cases nz : columnMap signs hj (Pi.single x 1) y = 0
  · simp [nz]
  have eq := column_support signs hj nz
  rw [pairWave, rowWave_eq signs hj eq]
  by_cases hY : x.Reads y Y
  · rw [colWave_next signs hj eq Z hY.tip]
    ring
  · simp [hY]

end ColumnStart
end Fourier.RectangleSchedule.Geometry
