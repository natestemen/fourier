import Fourier.StaircaseSweepJobs

/-!
# Two synchronized regions, including inactive work

The two sides of the staircase are padded separately. Thus even when
the saved diagrams vary in superposition the location of the change of
reading is fixed. The public number of slots is linear in b.
-/

noncomputable section
namespace Fourier.Staircase.Sweep
variable {b n : ℕ}

def slotBound (b : ℕ) := 92*(2*M+1)*b
def width (b : ℕ) := ranks (b/M)

theorem width_pos (b : ℕ) : 0 < width b := Nat.succ_pos _

namespace Layout
variable (D : Layout n b)

private theorem sum_jobs (w : ℕ) (xs : List Manifest)
    (ok : ∀ z ∈ xs, 0 < z.info.rows ∧ 0 < z.info.cols) :
    w * (xs.flatMap (Manifest.jobs w)).length ≤
      2 * ((xs.map Manifest.info).map Meeting.letters).sum +
        7 * w * ((xs.map Manifest.info).map Meeting.cells).sum := by
  induction xs with
  | nil => simp
  | cons z xs ih =>
    have step := z.job_count w (ok z (List.mem_cons_self ..))
    specialize ih (fun x h => ok x (List.mem_cons_of_mem _ h))
    rw [List.flatMap_cons,List.length_append,Nat.mul_add]
    simp only [List.map_cons,List.sum_cons]
    linarith only [step,ih]

theorem combined : ((D.early ++ D.late).flatMap (Manifest.jobs (width b))).length ≤ slotBound b := by
  have all (z : Manifest) (hz : z ∈ D.early ++ D.late) :
      0 < z.info.rows ∧ 0 < z.info.cols := D.nonempty _ (by
    rw [← D.entries]
    exact List.mem_map_of_mem hz)
  have h := sum_jobs (width b) _ all
  rw [D.entries] at h
  apply Nat.le_of_mul_le_mul_left _ (width_pos b)
  apply h.trans
  apply (Nat.add_le_add (Nat.mul_le_mul_left _ D.letter_bound)
    (Nat.mul_le_mul_left _ D.cell_bound)).trans_eq
  unfold slotBound width
  ring

def region (suffix : Bool) := if suffix then D.late else D.early

def stream (suffix : Bool) := (D.region suffix).flatMap (Manifest.jobs (width b))

theorem length_stream (s : Bool) : (D.stream s).length ≤ slotBound b := by
  have h := D.combined
  rw [List.flatMap_append,List.length_append] at h
  cases s <;> simp only [stream,region,Bool.false_eq_true,if_false,if_true] <;> omega

def padded (s : Bool) :=
  D.stream s ++ List.replicate (slotBound b - (D.stream s).length) Job.idle

theorem public_length (s : Bool) : (D.padded s).length = slotBound b := by
  rw [padded,List.length_append,List.length_replicate,Nat.add_sub_of_le (D.length_stream _)]

theorem public_width (s : Bool) {j : Job} (h : j ∈ D.padded s) : j.Fits (width b) := by
  rw [padded,List.mem_append] at h
  rcases h with h|h
  · obtain ⟨z,_,hz⟩ := List.mem_flatMap.mp h
    exact z.fits _ hz
  · rw [(List.mem_replicate.mp h).2]
    trivial

theorem public_trace (s : Bool) :
    (D.padded s).flatMap Job.actions = (D.region s).flatMap Manifest.actions := by
  have off (k : ℕ) : (List.replicate k Job.idle).flatMap Job.actions = [] := by
    induction k with
    | zero => rfl
    | succ k ih => rw [List.replicate_succ,List.flatMap_cons,ih];rfl
  rw [padded,List.flatMap_append,off,List.append_nil,stream,List.flatMap_assoc]
  simp only [Manifest.ordered _ _ (width_pos _)]

theorem public_execution {V : Type} (step : V → Event → V) (s : Bool) (v : V) :
    (D.padded s).foldl (fun x j => j.actions.foldl step x) v =
      (D.region s).foldl (fun x z => z.actions.foldl step x) v := by
  have collapse {α : Type} (f : α → List Event) (xs : List α) (v : V) :
      xs.foldl (fun x z => (f z).foldl step x) v = (xs.flatMap f).foldl step v := by
    induction xs generalizing v with
    | nil => rfl
    | cons a xs ih => rw [List.foldl_cons,ih,List.flatMap_cons,List.foldl_append]
  rw [collapse Job.actions,collapse Manifest.actions,public_trace]

end Layout
end Fourier.Staircase.Sweep
