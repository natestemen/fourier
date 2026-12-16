import Fourier.GridKernel

/-!
# The whole saved-shape grid, in chronological order

After a single save pass, present the pending table in the order of
this branch, run all its encounters, then clear the bank in reverse.
All branches have the same call order and the same two endpoints.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Contents.Reading.Bank Young Strip Layout Carrier.Circuit Arbitrary
variable {n b : ℕ} {a f : Frontier} {ps : List (Task b)} {s : Orientation}

def firstWindow (m : Record n b) {p : Task b} (h : Legal n p)
    (used : p::ps ⊆ itinerary m) (av : Reachable n (before n p) ((p::ps).flatMap batch)) :
    Window n b := ⟨m,p,used List.mem_cons_self,h,ps.flatMap batch,av⟩

def execute (K : Kernel n b s) (m : Record n b) {a f : Frontier} {ps : List (Task b)}
    (r : Trace n a ps f) (used : ps ⊆ itinerary m) (av : Reachable n a (ps.flatMap batch)) :
    Space s a (ps.flatMap batch) →ₗ[ℂ] Space s f [] :=
  match r with
  | .nil _ => LinearMap.id
  | .step h tail =>
    let q := firstWindow m h used av
    (execute K m tail (List.tail_subset _ |>.trans used) q.finish).comp (cross K q)

theorem exec_branch (sch : Schedule b) {K : Kernel n b s} (ok : Correct K)
    (m : Record n b) (r : Trace n a ps f) (used : ps ⊆ itinerary m)
    (av : Reachable n a (ps.flatMap batch)) (last : Reachable n f [])
    (v : GroupN n → ℂ) :
    execute K m r used av (branch s av v m) = branch s last v m := by
  induction r with
  | nil => rfl
  | @step p ps f h tail ih =>
    let q := firstWindow m h used av
    change execute K m tail _ q.finish (cross K q (branch s q.reach v q.file)) = _
    rw [cross_branch sch ok]
    exact ih _ q.finish last

theorem end_ready (n : ℕ) : Ready n n (finalPath n n) [] :=
  ⟨cells n n,by simp,traverse n n⟩

def runBranch (sch : Schedule b) (small : n ≤ b) (K : Kernel n b s) (m : Record n b) :
    Space s (initial n n) (cells n n) →ₗ[ℂ] Space s (finalPath n n) [] :=
  let e := rearranged sch small m
  (execute K m (plan sch small m) (List.Subset.refl _)
    ((Reachable.start n).relist e)).comp (wire s (initial n n) e).toLinearMap

theorem run_branch (sch : Schedule b) (small : n ≤ b) {K : Kernel n b s}
    (ok : Correct K) (m : Record n b) (v : GroupN n → ℂ) :
    runBranch sch small K m (branch s (.start n) v m) =
      branch s (.of_ready (end_ready n)) v m := by
  rw [runBranch,LinearMap.comp_apply,LinearEquiv.coe_coe,branch_relist]
  exact exec_branch sch ok m _ _ _ _ v

/-- A single save pass at the initial cut, the stored-file dependent sweep,
and a single restore pass at the final cut. -/
def runBank (sch : Schedule b) (small : n ≤ b) (K : Kernel n b s) (v : GroupN n → ℂ) :=
  let z := store b (actions b s (.start n)) (keys b) (v ∘ native s n)
  clear b (actions b s (.of_ready (end_ready n))) (keys b)
    (fun m => runBranch sch small K m (z m))

theorem run_clean (sch : Schedule b) (small : n ≤ b) {K : Kernel n b s} (ok : Correct K)
    (v : GroupN n → ℂ) :
    runBank sch small K v = put (blank _) (anyCut s (.of_ready (end_ready n)) v) := by
  have h : anyCut s (.start n) v = v ∘ native s n := by
    change anyCut s (.of_ready (ready_initial n n)) v = _
    rw [anyCut_public s (ready_initial n n),cutMap_initial]
  rw [runBank,← h]
  have he := funext (fun m => run_branch sch small ok m v)
  exact (congrArg (clear b (actions b s (.of_ready (end_ready n))) (keys b)) he).trans
    (branch_clear b s _ v)

def lastLabel (s : Orientation) (l : Label n) :=
  (chainsEquiv (grid s) n n).symm (chainsOf s l)

theorem terminal (s : Orientation) (v : GroupN n → ℂ) (l : Label n) :
    anyCut s (.of_ready (end_ready n)) v (lastLabel s l) = fourier n v l := by
  rw [anyCut_public,← transform_eq s n,transform_apply]
  have he : v ∘ native s n =
      (v ∘ readTable) ∘ tableEquiv (g := grid s) rfl rfl n n := by
    funext X
    simp only [Function.comp_apply,native_selected,readTable_eq]
  change (tailPath (end_ready n)).undo (splits (signs s n))
    (Geometry.rectangle (signs s n) (v ∘ native s n)) (lastLabel s l) = _
  rw [Subsingleton.elim (tailPath (end_ready n)) (.nil _),he]
  rfl

theorem grid_fourier (sch : Schedule b) (small : n ≤ b) {K : Kernel n b s}
    (ok : Correct K) (v : GroupN n → ℂ) (m : Record n b) (l : Label n) :
    runBank sch small K v m (lastLabel s l) = if m = blank _ then fourier n v l else 0 := by
  rw [run_clean sch small ok,put]
  split
  · exact terminal s v l
  · rfl

theorem reference_fourier (sch : Schedule b) (small : n ≤ b) (s : Orientation)
    (v : GroupN n → ℂ) (m : Record n b) (l : Label n) :
    runBank sch small (reference n b s) v m (lastLabel s l) =
      if m = blank _ then fourier n v l else 0 :=
  grid_fourier sch small (reference_correct n b s) v m l

end Fourier.RectangleSchedule.UnitGrid.Chunks
