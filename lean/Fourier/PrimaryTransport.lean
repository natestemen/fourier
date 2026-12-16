import Fourier.PrimarySchedule

/-!
# Transport of the saved primary chunks

Between encounters a chunk's bands need not be contiguous. Its
transported action is used as a mathematical reference. Changes
will restrict it to consecutive slab intervals. At the end the
actual new chunk intervals are exactly the transported copies.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents.Reading.Bank Carrier.Circuit Layout

variable {N b : ℕ} {X : Type} (D : Action N X) (P : Plan N)

abbrev Bank (P : Plan N) (b : ℕ) := Chunks.File P (w b) (chunks b)
abbrev amount (P : Plan N) (b : ℕ) := Chunks.amount (j := chunks b) P (w b)
abbrev Saved (P : Plan N) (b : ℕ) := Shapes P (w b) (chunks b)

theorem chunk_cover (sch : Schedule b) : b ≤ w b * chunks b := by
  have pos := sch.w_pos
  have hm := Nat.mod_lt (b+w b-1) pos
  have hd := Nat.mod_add_div (b+w b-1) (w b)
  unfold chunks
  omega

theorem stop (sch : Schedule b) : w b < 2^t b := by
  have half := sch.half
  have pos := sch.w_pos
  have h := (log_bin (b := b) (by omega)).2
  have p := Nat.pow_le_pow_right (by decide : 0 < 2) (Nat.sub_le (t b) 1)
  omega

variable {P}

theorem covered (sch : Schedule b) (size : P.x + P.y ≤ b) (A : Saved P b) :
    Covers P (t b) (chunks b) (volume A) :=
  covers A (stop sch) ((by omega : P.x ≤ b).trans (chunk_cover sch))
    ((by omega : P.y ≤ b).trans (chunk_cover sch))

theorem sweep_exact (sch : Schedule b) (size : P.x + P.y ≤ b) (A : Saved P b) :
    (run N (volume A) P.a ((tasks b).map Subtype.val)).perm = P.perm := by
  have h := covered sch size A
  have fit : P.a + (width (volume A) (source b) + width (volume A) (target b)) ≤ N := by
    rw [source,target,h.first,h.second];exact Benes.width_fit _
  have tr : Trace (source b ++ target b) ((tasks b).map Subtype.val)
      (target b ++ source b) := task_trace b
  have e := tr.exchange (Secondary.unique true _ _) fit
  apply e.trans
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Benes.panel_at,Plan.at_slot,source,target,h.first,h.second]
  have := P.ab
  have := P.bc
  unfold Plan.x Plan.y
  split_ifs <;> omega

def carried (P : Plan N) (b : ℕ) (p : GroupN N) : Family (amount P b) X :=
  fun i g => D (p * Benes.put _ (Chunks.fit P (w b) false i) g * p⁻¹)

variable {D} (law : Law D) (P : Plan N) (b : ℕ)

theorem begin_carried (D : Action N X) :
    carried D P b 1 = Chunks.family P (w b) D false := by
  funext i g
  simp [carried,Chunks.family]

include law

theorem step_across (p q : GroupN N) (i : Key b) :
    Across (carried D P b p i) (carried D P b (q*p) i) (D q).toLinearMap := by
  intro g z
  change D _ (D _ z) = D _ (D _ z)
  rw [law.mul,law.mul]
  simp only [mul_inv_rev,mul_assoc,inv_mul_cancel,mul_one]

theorem initial_across (p : GroupN N) (i : Key b) :
    Across (Chunks.family P (w b) D false i) (carried D P b p i) (D p).toLinearMap := by
  simpa only [mul_one,begin_carried] using step_across law P b 1 p i

theorem carried_law (p : GroupN N) (i : Key b) : Law (carried D P b p i) := by
  constructor
  · intro z
    simp only [carried,map_one,mul_one,mul_inv_cancel,law.one]
  · intro g h z
    unfold carried
    rw [law.mul,map_mul]
    simp [mul_assoc]

theorem independent (p : GroupN N) : Independent (carried D P b p) := by
  intro i l ne g h z
  obtain ⟨z,rfl⟩ := (D p).surjective z
  have r (u : Key b) (f : GroupN (amount P b u)) (v : X → ℂ) :
      carried D P b p u f (D p v) = D p (Chunks.family P (w b) D false u f v) :=
    initial_across law P b p u f v
  rw [r,r,r,r,Chunks.independent P (w b) law i l ne]

theorem initial_ready (p : GroupN N) (m : Bank P b) (z : X → ℂ) (i : Key b) :
    Prepared b (carried D P b p i) (m i)
      (D p (store b (Chunks.family P (w b) D false) (Chunks.keys (chunks b)) z m)) :=
  (store_prepared b (Chunks.laws P (w b) law false) (Chunks.independent P (w b) law)
    _ (Chunks.unique _) z m i (Chunks.member _)).map (initial_across law P b p i)

end Fourier.Primary
