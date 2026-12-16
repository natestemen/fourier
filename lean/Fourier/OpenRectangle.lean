import Fourier.OpenFuture

/-!
# The full open rectangle on physical deletion masks

Incoming and outgoing chains can have nonempty endpoints. At each
seam the future acts on the actual prefix of the left tableau. Each
supported next sector has identical future data after a column.
The telescoping identity therefore holds on arbitrary superpositions
of cuts and on both tableau indices at once.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Young DiagramWindow Edge
variable {g : Geometry} {r q j m n k M : ℕ}

private def reRoot (e : m = M) (f : Young.Cut.Mask m k → Root)
    (b : Young.Cut.Mask M k) : Root :=
  fun d T => rebase e (fun a => f a d T) b

private theorem public_step (em : m = M) (en : n = m+k)
    (f : Young.Cut.Mask m k → Root) (v : Root → {d : ℕ} → Label d → ℂ)
    (w : {d : ℕ} → Label d → ℂ)
    (h : ∀ t : Label n, Young.Cut.sweepAt en (fun b l => v (f b) l) t = w t)
    (t : Label (M+k)) :
    Young.Cut.suffix M k (fun b l => v (reRoot em f b) l) t = w t := by
  subst M n
  exact h t

def rootedSeam (x : g.Seam r q j) (z w : Root) {n : ℕ} (l : Label n) :=
  g.rooted (fun i => x.shape (r-i+j)) x.shape r j z w l

variable (signs : g.Opposite r q) (z w : Root)

theorem rooted_step (hj : j < q) (x : g.Seam r q j) (t : Label (g.rank (j+1))) :
    Young.Cut.suffix (g.rank j) (g.capacity (col j))
      (fun b l => rootedSeam x (nextRoot signs z hj x b) w l) t =
      ∑ y : g.Seam r q (j+1), columnMap signs hj (Pi.single (g.openSeam r hj x) 1) y *
        rootedSeam y z w t := by
  let X := g.openSeam r hj x
  let u := X.liftRoot hj z
  refine public_step (X.rank_eq hj) (X.length_eq signs hj) (X.transfer signs hj u)
    (fun f {_} l => rootedSeam x f w l)
    (fun {_} l => ∑ y : g.ColumnEnd r q j, columnMap signs hj (Pi.single X 1) y *
      rootedSeam y z w l) ?_ t
  intro l
  have h := X.open_pair_sweep signs hj w u z (X.lift_loaded hj z) (X.lift_eval hj z) l
  have e : X.send signs hj w u =
      fun b l => rootedSeam x (X.transfer signs hj u b) w l := by
    have eq (f : Root) {d : ℕ} (l : Label d) :
        g.rooted X.old X.shape r j f w l = rootedSeam x f w l := by
      unfold rootedSeam
      dsimp only [X]
      rw [Seam.row_shapes,openSeam_shape]
    funext b t
    exact eq _ _
  rw [e] at h
  exact h

def openSeamState (hj : j ≤ q) (x : g.Seam r q j) : g.Physical q j :=
  fun p l => rootedSeam x (openFuture signs z hj x p) w l

theorem open_seam_step (hj : j < q) (x : g.Seam r q j) :
    g.consume hj (openSeamState signs z w hj.le x) =
      ∑ y : g.Seam r q (j+1), columnMap signs hj (Pi.single (g.openSeam r hj x) 1) y •
        openSeamState signs z w hj y := by
  funext a t
  change Young.Cut.suffix (g.rank j) (g.capacity (col j))
    (fun b l => rootedSeam x (openFuture signs z hj.le x (g.joinMask hj (a,b))) w l) t = _
  simp only [openFuture_first,rooted_step,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]
  refine Finset.sum_congr rfl fun y _ => ?_
  by_cases nz : columnMap signs hj (Pi.single (g.openSeam r hj x) 1) y = 0
  · simp [nz]
  have e := column_support signs hj nz
  rw [openFuture_eq signs z hj (following_ahead signs hj (x := x) ⟨rfl,fun _ _ => rfl⟩ e)]
  rfl

def openEncoded (hj : j ≤ q) (v : g.Seam r q j → ℂ) : g.Physical q j :=
  ∑ x, v x • openSeamState signs z w hj x

theorem openEncoded_step (hj : j < q) (v : g.Seam r q j → ℂ) :
    g.consume hj (openEncoded signs z w hj.le v) = openEncoded signs z w hj (advance signs hj v) := by
  unfold openEncoded
  rw [consume_sum]
  funext p l
  simp only [open_seam_step signs z w hj,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,
    advance_entry,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun y _ => Finset.sum_congr rfl fun x _ => ?_
  ring


def openFinish (y : g.Cut (finalPath r q) []) (l : Label (g.rank q)) :=
  rootedSeam ((g.lastSeam r q).symm y) z w l

theorem open_last (x : g.Seam r q q) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest le_rfl) (openSeamState signs z w le_rfl x) l =
      rootedSeam x z w l := by
  have aux {m d : ℕ} (e : m = m+d) (hd : d = 0) (v : Label m → ℂ) (t : Label m) :
      Young.Cut.sweepAt e (fun _ => v) t = v t := by subst d; rfl
  unfold openSeamState
  simp only [openFuture_end]
  exact aux _ (g.rest_end q) _ l

theorem open_suffix {j : ℕ} (hj : j ≤ q) (v : g.Seam r q j → ℂ) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest hj) (openEncoded signs z w hj v) l =
      ∑ y, remainder signs hj v y * openFinish z w y l := by
  rcases hj.eq_or_lt with e | lt
  · subst j
    rw [remainder_last,openEncoded,Young.Cut.sweepAt_sum]
    simp only [open_last,renameSpace_apply,openFinish]
    exact (Equiv.sum_comp (g.lastSeam r q).symm (fun x => v x * rootedSeam x z w l)).symm
  · rw [← consume_suffix g lt,openEncoded_step,remainder_step signs lt]
    exact open_suffix (j := j+1) lt (advance signs lt v) l
termination_by q-j
decreasing_by omega

def openStart (v : g.Cut (initial r q) (cells r q) → ℂ) :=
  openEncoded signs z w (Nat.zero_le q) (renameSpace (g.firstSeam r q) v)

/-- Exact open block identity on the physical singleton network. -/
theorem open_rectangle (v : g.Cut (initial r q) (cells r q) → ℂ) (l : Label (g.rank q)) :
    Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) (openStart signs z w v) l =
      ∑ y, rectangle signs v y * openFinish z w y l := by
  rw [openStart,open_suffix,split_rectangle signs (Nat.zero_le q)]
  rfl

end Fourier.RectangleSchedule.Geometry
