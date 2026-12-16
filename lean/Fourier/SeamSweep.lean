import Fourier.ColumnWave
import Fourier.ColumnFuture

/-!
# Physical realization of the signed rectangle

At each straight seam the unprocessed deletion masks are tensorized
with the two signed tableau chains. Sweeping one full column advances
the geometric state, with no measurement or choice of output sector.
The equality holds on arbitrary complex superpositions and every output
coordinate, including coordinates outside the signed chains.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Young DiagramWindow Edge
variable {g : Geometry} {r q j : ℕ}

def seamWave (x : g.Seam r q j) {n : ℕ} (l : Label n) :=
  g.pairWave (fun i => x.shape (r-i+j)) x.shape r j l

def finishWave (y : g.Cut (finalPath r q) []) (l : Label (g.rank q)) :=
  seamWave ((g.lastSeam r q).symm y) l

variable (signs : g.Opposite r q)

def encodeSeam (hj : j ≤ q) (x : g.Seam r q j) : g.Physical q j :=
  fun p l => future signs hj x p * seamWave x l

theorem encode_step (right : g.right = ⊥) (hj : j < q) (x : g.Seam r q j) :
    g.consume hj (encodeSeam signs hj.le x) =
      ∑ y : g.Seam r q (j+1), columnMap signs hj (Pi.single (g.openSeam r hj x) 1) y •
        encodeSeam signs hj y := by
  funext p l
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
  refine assigned_step signs hj x (fun {_} t => seamWave x t)
    (fun y {_} t => seamWave y t) ?_ p l
  intro X t
  have h := X.pair_sweep signs hj right t
  have he : X.feed signs hj =
      fun b s => X.assignment signs hj b * seamWave x s := by
    have wave {n : ℕ} (l : Label n) : g.pairWave X.old X.shape r j l = seamWave x l := by
      unfold seamWave
      dsimp only [X]
      rw [Seam.row_shapes, openSeam_shape]
    funext b s
    exact congrArg ((X.assignment signs hj b) * ·) (wave s)
  rw [he] at h
  exact h

def encoded (hj : j ≤ q) (v : g.Seam r q j → ℂ) : g.Physical q j :=
  ∑ x, v x • encodeSeam signs hj x

theorem encoded_step (right : g.right = ⊥) (hj : j < q) (v : g.Seam r q j → ℂ) :
    g.consume hj (encoded signs hj.le v) = encoded signs hj (advance signs hj v) := by
  unfold encoded
  rw [consume_sum]
  funext p l
  simp only [encode_step signs right hj,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    advance_entry,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun x _ => ?_
  ring

/-- Sweeping past any number of completed columns preserves the result. -/
theorem sweep_through (right : g.right = ⊥) (hj : j ≤ q)
    (v : g.Cut (initial r q) (cells r q) → ℂ) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest hj) (encoded signs hj (through signs j hj v)) l =
      Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q))
        (encoded signs (Nat.zero_le q) (renameSpace (g.firstSeam r q) v)) l := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [through,LinearMap.comp_apply,← encoded_step signs right,
      consume_suffix,ih (Nat.le_of_lt hj)]

private theorem empty_suffix {m d : ℕ} (e : m = m+d) (hd : d = 0)
    (v : Label m → ℂ) (l : Label m) :
    Young.Cut.sweepAt e (fun _ => v) l = v l := by
  subst d
  rfl

theorem sweep_last (x : g.Seam r q q) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest le_rfl) (encodeSeam signs le_rfl x) l = seamWave x l := by
  unfold encodeSeam
  simp only [future_end,one_mul]
  exact empty_suffix _ (by simp [rest]) _ _

theorem sweep_rectangle (right : g.right = ⊥)
    (v : g.Cut (initial r q) (cells r q) → ℂ) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q))
        (encoded signs (Nat.zero_le q) (renameSpace (g.firstSeam r q) v)) l =
      ∑ y, rectangle signs v y * finishWave y l := by
  rw [← sweep_through signs right le_rfl,rectangle_columns,encoded,Young.Cut.sweepAt_sum]
  simp only [sweep_last,renameSpace_apply,finishWave]
  exact (Equiv.sum_comp (g.lastSeam r q).symm
    (fun x => through signs q le_rfl v x * seamWave x l)).symm

end Fourier.RectangleSchedule.Geometry
