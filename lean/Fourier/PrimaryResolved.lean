import Fourier.PrimaryMixed

/-!
# Both branches of the primary sweep

The opposite-sign branch is the physical ribbon program. For equal
signs the interface is the action on two signed words. Direct use
of the grouped secondary circuit gives one unconditional ideal
realization. The virtual-suffix realization can use the same
interface to control the ambient corner cost.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Contents.Reading.Bank Carrier.Circuit Layout

variable {N b z : ℕ} {P : Plan N} {X : Type} {D : Action N X}

abbrev EqualKernel (P : Plan N) (b : ℕ) (X : Type) :=
  (A : Saved P b) → (m : Task b) → Fits A m → (X → ℂ) → X → ℂ

def EqualCorrect (D : Action N X) (z : ℕ) (E : EqualKernel P b X) :=
  ∀ A m h v, m.same z = true → Words D A m z v → E A m h v = D (exchange A m h).perm v

def dispatch (D : Action N X) (z : ℕ) (E : EqualKernel P b X) : Kernel P b X :=
  fun A _ m v =>
    if h : Fits A m then
      if m.same z then E A m h v else D (mixed A m z).perm v
    else v

theorem dispatch_correct (sch : Schedule b) (small : P.x + P.y ≤ b) (pos : 0 < z)
    {E : EqualKernel P b X} (equal : EqualCorrect D z E) :
    Correct D z (dispatch D z E) := by
  apply sufficient sch small pos
  intro A p m h v words
  rw [dispatch,dif_pos h]
  split
  next same => exact equal _ _ _ _ same words
  next => rw [words.mixed_perm h]

theorem dispatch_clean (law : Law D) (sch : Schedule b) (small : P.x + P.y ≤ b)
    (pos : 0 < z) {E : EqualKernel P b X} (equal : EqualCorrect D z E) (v : X → ℂ) :
    circuit D z (dispatch D z E) v = put (blank _) (D P.perm v) :=
  clean law sch small (dispatch_correct sch small pos equal) v

def direct (D : Action N X) (P : Plan N) (b : ℕ) : EqualKernel P b X :=
  fun A m h v =>
    Chunks.circuit D (exchange A m h) (u b) (t b) (J (t b)) v (blank _)

theorem exchange_caps (A : Saved P b) (m : Task b) (h : Fits A m) :
    (exchange A m h).x ≤ w b ∧ (exchange A m h).y ≤ w b := by
  have x := volume_bound A m.val.x
  have y := volume_bound A m.val.y
  simp only [exchange,Benes.panelPlan,Plan.x,Plan.y,xWidth,yWidth]
  omega

theorem direct_clean (law : Law D) (sch : Schedule b) (A : Saved P b) (m : Task b)
    (h : Fits A m) (v : X → ℂ) :
    Chunks.circuit D (exchange A m h) (u b) (t b) (J (t b)) v =
      put (blank _) (D (exchange A m h).perm v) := by
  obtain ⟨x,y⟩ := exchange_caps A m h
  exact Chunks.clean law (Secondary.stop sch) (x.trans sch.cover) (y.trans sch.cover) v

theorem direct_correct (law : Law D) (sch : Schedule b) (P : Plan N) (z : ℕ) :
    EqualCorrect D z (direct D P b) := by
  intro A m h v _ _
  rw [direct,direct_clean law sch,put,if_pos rfl]

theorem realized (law : Law D) (sch : Schedule b) (small : P.x + P.y ≤ b) (pos : 0 < z)
    (v : X → ℂ) :
    circuit D z (dispatch D z (direct D P b)) v = put (blank _) (D P.perm v) :=
  dispatch_clean law sch small pos (direct_correct law sch _ _) v

theorem same_count {A : Saved P b} {m : Task b} (sch : Schedule b) (pos : 0 < z)
    (same : m.same z = true) :
    (leftWord A m z).length * z ≤ Reading.count b * ((t b+1)*w b) ∧
    (rightWord A m z).length * z ≤ Reading.count b * ((t b+1)*w b) := by
  have sizes := choice_bound (w b) z m.val.x.band m.val.y.band
  dsimp only at sizes
  split at sizes
  next =>
    simp only [leftWord,rightWord,word_length]
    exact ⟨same_budget sch _ _ pos sizes.1,same_budget sch _ _ pos sizes.2⟩
  next ne => exact (ne ((m.same_iff z).mp same)).elim

end Fourier.Primary
