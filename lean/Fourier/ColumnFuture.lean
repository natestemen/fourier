import Fourier.ColumnRanks

/-!
# All remaining physical assignments

Splice the actual column masks in chronological order. A continuation
is used to supply well-typed data for later columns. Its choice does
not affect any amplitude since each assignment depends only on bits.
One physical suffix block consumes exactly the first assignment and
leaves the common mask of every possible next geometric cut.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents

variable {m k l d N : ℕ}

def spliceAt (m : ℕ) (e : d = k+l) : Mask (m+k) l × Mask m k ≃ Mask m d :=
  (splice m k l).trans (Equiv.cast (congrArg (Mask m) e.symm))

def consume (e : d = k+l) (x : Space m d) : Space (m+k) l :=
  fun a => suffix m k (fun b => x (spliceAt m e (a,b)))

theorem consume_suffix (e : d = k+l) (h : N = m+d) (h' : N = m+k+l)
    (x : Space m d) (u : Label N) :
    sweepAt h' (consume e x) u = sweepAt h x u := by
  subst d
  subst N
  have aux {n : ℕ} (hn : n = m+k+l) (t : Label n) :
      sweepAt hn (consume (show k+l = k+l from rfl) x) t =
      sweepAt (hn.trans (Nat.add_assoc m k l)) x t := by
    subst n
    exact suffix_splice x t
  exact aux rfl u

theorem suffix_scale (z : ℂ) (v : Space m k) (l : Label (m+k)) :
    suffix m k (z • v) l = z * suffix m k v l := by
  let F := (front m k).symm.trans (fourier (m+k))
  have h (w : Space m k) : suffix m k w = F w := by
    obtain ⟨x,rfl⟩ := (front m k).surjective w
    unfold F
    rw [factorization, LinearEquiv.trans_apply, LinearEquiv.symm_apply_apply]
  rw [h,h,map_smul,Pi.smul_apply,smul_eq_mul]

theorem consume_tensor (e : d = k+l) (f : Mask m d → ℂ)
    (a : Mask (m+k) l → ℂ) (b : Mask m k → ℂ)
    (hf : ∀ u v, f (spliceAt m e (u,v)) = a u * b v)
    (w : Label m → ℂ) (u : Mask (m+k) l) (t : Label (m+k)) :
    consume e (fun p s => f p * w s) u t =
      a u * suffix m k (fun v s => b v * w s) t := by
  unfold consume
  rw [← suffix_scale]
  refine congrArg (fun z : Space m k => suffix m k z t) ?_
  funext v s
  simp only [hf,Pi.smul_apply,smul_eq_mul,mul_assoc]

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry
open Edge Young
variable {r q j : ℕ} {g : Geometry} (signs : g.Opposite r q)

abbrev Pending (g : Geometry) (q j : ℕ) := Young.Cut.Mask (g.rank j) (g.rest q j)
abbrev Slots (g : Geometry) (j : ℕ) := Young.Cut.Mask (g.rank j) (g.capacity (col j))

def joinMask (g : Geometry) (hj : j < q) :
    g.Pending q (j+1) × g.Slots j ≃ g.Pending q j :=
  Young.Cut.spliceAt (g.rank j) (g.rest_step hj)

def future : {j : ℕ} → j ≤ q → g.Seam r q j → g.Pending q j → ℂ
  | j, _, x, p =>
    if hj : j < q then
      let u := (g.joinMask hj).symm p
      future hj (following signs hj x) u.1 * firstMask signs hj x u.2
    else 1
termination_by j _ _ _ => q-j
decreasing_by omega

theorem future_end (x : g.Seam r q q) (p : g.Pending q q) :
    future signs le_rfl x p = 1 := by
  rw [future,dif_neg (lt_irrefl q)]

theorem future_first (hj : j < q) (x : g.Seam r q j) (a : g.Pending q (j+1))
    (b : g.Slots j) :
    future signs hj.le x (g.joinMask hj (a,b)) =
      future signs hj (following signs hj x) a * firstMask signs hj x b := by
  rw [future,dif_pos hj,Equiv.symm_apply_apply]

theorem future_eq {j : ℕ} (hj : j ≤ q) {x z : g.Seam r q j} (h : x.bits = z.bits) :
    future signs hj x = future signs hj z := by
  funext p
  by_cases lt : j < q
  · obtain ⟨⟨a,b⟩,rfl⟩ := (g.joinMask lt).surjective p
    rw [future_first,future_first,firstMask_eq signs lt h,
      future_eq (j := j+1) lt (following_bits signs lt h (following_unchanged signs lt z))]
  · rw [future,dif_neg lt,future,dif_neg lt]
termination_by q-j
decreasing_by omega

theorem future_step (hj : j < q) (x : g.Seam r q j) {y : g.Seam r q (j+1)}
    (e : Unchanged r (column r j) (g.openSeam r hj x) y)
    (a : g.Pending q (j+1)) (b : g.Slots j) :
    future signs hj.le x (g.joinMask hj (a,b)) =
      future signs hj y a * firstMask signs hj x b := by
  rw [future_first,future_eq signs hj (following_bits signs hj (x := x) rfl e)]

abbrev Physical (g : Geometry) (q j : ℕ) := Young.Cut.Space (g.rank j) (g.rest q j)

def consume (g : Geometry) (hj : j < q) (v : g.Physical q j) : g.Physical q (j+1) :=
  Young.Cut.consume (g.rest_step hj) v

theorem consume_suffix (g : Geometry) (hj : j < q) (v : g.Physical q j)
    (u : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest hj) (g.consume hj v) u =
      Young.Cut.sweepAt (g.rank_rest hj.le) v u :=
  Young.Cut.consume_suffix (g.rest_step hj) (g.rank_rest hj.le) (g.rank_rest hj) v u

theorem consume_future (hj : j < q) (x : g.Seam r q j) {y : g.Seam r q (j+1)}
    (e : Unchanged r (column r j) (g.openSeam r hj x) y)
    (w : Label (g.rank j) → ℂ) (a : g.Pending q (j+1)) (t : Label (g.rank (j+1))) :
    g.consume hj (fun p s => future signs hj.le x p * w s) a t =
      future signs hj y a * Young.Cut.suffix (g.rank j) (g.capacity (col j))
        (fun b s => firstMask signs hj x b * w s) t :=
  Young.Cut.consume_tensor (g.rest_step hj) _ _ _ (future_step signs hj x e) w a t



/-- Eliminate the bookkeeping casts between physical diagram cardinalities
and the public ranks of two successive seams. The wave functions are
defined at every tableau rank. -/
private theorem change_rank {m M n k : ℕ} (em : m = M) (en : n = m+k)
    (f : Young.Cut.Mask m k → ℂ) (v w : {u : ℕ} → Label u → ℂ)
    (e : ∀ t : Label n, Young.Cut.sweepAt en (fun b l => f b * v l) t = w t)
    (t : Label (M+k)) :
    Young.Cut.suffix M k (fun b l => rebase em f b * v l) t = w t := by
  subst M n
  exact e t

/-- A computation on the first block at its physical input and output
sizes lifts to a computation with all later masks in superposition.
Only supported outputs need to carry the same spectator. -/
theorem assigned_step (hj : j < q) (x : g.Seam r q j)
    (v : {u : ℕ} → Label u → ℂ) (w : g.ColumnEnd r q j → {u : ℕ} → Label u → ℂ)
    (e : let X := g.openSeam r hj x
         ∀ t : X.terminal,
           Young.Cut.sweepAt (X.length_eq signs hj) (fun b l => X.assignment signs hj b * v l) t =
            ∑ y : g.ColumnEnd r q j, columnMap signs hj (Pi.single X 1) y * w y t)
    (a : g.Pending q (j+1)) (t : Label (g.rank (j+1))) :
    g.consume hj (fun p s => future signs hj.le x p * v s) a t =
      ∑ y : g.ColumnEnd r q j, columnMap signs hj (Pi.single (g.openSeam r hj x) 1) y *
        (future signs hj y a * w y t) := by
  let X := g.openSeam r hj x
  have h := change_rank (X.rank_eq hj) (X.length_eq signs hj) (X.assignment signs hj)
    (@v) (fun {_} l => ∑ y : g.ColumnEnd r q j, columnMap signs hj (Pi.single X 1) y * w y l) e t
  rw [consume_future signs hj x (following_unchanged signs hj x)]
  change future signs hj (following signs hj x) a *
    Young.Cut.suffix (g.rank j) (g.capacity (col j))
      (fun b s => rebase (X.rank_eq hj) (X.assignment signs hj) b * v s) t = _
  rw [h,Finset.mul_sum]
  refine Finset.sum_congr rfl fun y _ => ?_
  by_cases nz : columnMap signs hj (Pi.single X 1) y = 0
  · rw [nz,zero_mul,mul_zero,zero_mul]
  · have u := column_support signs hj nz
    have eq := following_bits signs hj (x := x) (z := x) rfl u
    rw [future_eq signs hj eq,mul_left_comm]
    rfl

theorem consume_sum {ι : Type} [Fintype ι] (g : Geometry) (hj : j < q) (c : ι → ℂ)
    (v : ι → g.Physical q j) :
    g.consume hj (∑ i, c i • v i) = ∑ i, c i • g.consume hj (v i) := by
  funext a t
  let w (i : ι) : Young.Cut.Space (g.rank j) (g.capacity (col j)) :=
    fun b => v i (g.joinMask hj (a,b))
  have h : (fun b => (∑ i, c i • v i) (g.joinMask hj (a,b))) = ∑ i, c i • w i := by
    funext b
    simp [w,Finset.sum_apply]
  change Young.Cut.suffix (g.rank j) (g.capacity (col j))
    (fun b => (∑ i, c i • v i) (g.joinMask hj (a,b))) t = _
  rw [h,Young.Cut.suffix_sum]
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Young.Cut.suffix_scale]
  rfl

end Fourier.RectangleSchedule.Geometry
