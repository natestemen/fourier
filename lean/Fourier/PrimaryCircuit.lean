import Fourier.PrimaryExecution

/-!
# Primary save, encounter sweep and release

Only the extracted shape entries control the branch program. At
the destination the saved registers return to blank, for arbitrary
superpositions of copies and with either or both panels empty.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents.Reading.Bank Carrier.Circuit Layout

variable {N b : ℕ} {X : Type} {P : Plan N} (D : Action N X)
    (z : ℕ) (K : Kernel P b X)

def branch (m : Bank P b) (v : X → ℂ) :=
  if full : Chunks.Full m then execute D z K m full 1 (tasks b) v else v

def circuit (v : X → ℂ) : Bank P b → X → ℂ :=
  clear b (Chunks.family P (w b) D true) (Chunks.keys (chunks b))
    (fun m => branch D z K m (prepared D m v))

variable {D z K}

theorem full_of_ne (law : Law D) {m : Bank P b} {v : X → ℂ}
    (nz : prepared D m v ≠ 0) : Chunks.Full m := by
  intro i
  have h := store_prepared b (Chunks.laws P (w b) law false) (Chunks.independent P (w b) law)
    (Chunks.keys (chunks b)) (Chunks.unique _) v m i (Chunks.member _)
  cases e : m i with
  | none => rw [e] at h; exact (nz h).elim
  | some r => exact ⟨r,rfl⟩

theorem branch_eq (law : Law D) (sch : Schedule b) (size : P.x + P.y ≤ b)
    (ok : Correct D z K) (m : Bank P b) (v : X → ℂ) :
    branch D z K m (prepared D m v) = D P.perm (prepared D m v) := by
  rw [branch]
  split
  next full =>
    have e := remaining m full law sch ok v (tasks b) (Trace.nil _) (task_trace b)
    dsimp only at e
    rw [Secondary.run,Benes.Program.perm,law.one,mul_one,sweep_exact sch size] at e
    exact e
  next h =>
    have e : prepared D m v = 0 := of_not_not fun nz => h (full_of_ne law nz)
    rw [e,map_zero]

theorem clean (law : Law D) (sch : Schedule b) (size : P.x + P.y ≤ b)
    (ok : Correct D z K) (v : X → ℂ) :
    circuit D z K v = put (blank _) (D P.perm v) := by
  rw [circuit]
  simp_rw [branch_eq law sch size ok]
  exact Contents.Reading.Bank.clean b (Chunks.laws P (w b) law false)
    (Chunks.laws P (w b) law true) (Chunks.across P (w b) law) _ v

/-- An ideal physical exchange is always admissible. Only the signed
restriction of each local implementation needs to agree with it. -/
def idealKernel (D : Action N X) (P : Plan N) (b : ℕ) : Kernel P b X :=
  fun A _ i => D (step A i)

theorem ideal_correct (D : Action N X) (P : Plan N) (b z : ℕ) :
    Correct D z (idealKernel D P b) := fun _ _ _ _ _ _ _ => rfl

theorem ideal_clean (law : Law D) (sch : Schedule b) (size : P.x + P.y ≤ b)
    (z : ℕ) (v : X → ℂ) :
    circuit D z (idealKernel D P b) v = put (blank _) (D P.perm v) :=
  clean law sch size (ideal_correct _ _ _ _) _

end Fourier.Primary
