import Fourier.StreamTransversal
import Fourier.PlacementAction
import Fourier.Matching

/-!
# Recover the cut mask of a signed induction stream

The rank permutation in the cut decomposition is the identity exactly
when the active images are increasing. There is no order restriction on
pending images. Each stream preserves this condition, even when started
from an arbitrary pending assignment.
-/

noncomputable section

namespace Fourier.Young.SignedInduction.Stream

variable {n h M r : ℕ}

/-- Only the active sources are ordered. The names of pending sources
may occur in any order. -/
def OldIncreasing (m : ℕ) (g : GroupN n) : Prop :=
  ∀ i j : Fin n, i < j → j.val < m → g i < g j

theorem Increasing.old {g : GroupN n} (inc : Increasing M g) : OldIncreasing M g :=
  fun i j lt hj => inc i j lt (iff_of_true (lt_trans (Fin.lt_def.mp lt) hj) hj)

theorem OldIncreasing.recast {b : ℕ} {g : GroupN n} (inc : OldIncreasing M g)
    (e : n = b) : OldIncreasing M (Stream.recast e g) := by
  subst b
  exact inc

variable (d : Stream n h M) (g : GroupN n)

/-- At the next cut every existing active source has its previous image. -/
theorem perm_step_active {t : ℕ} (ht : t+1 ≤ h) (i : Fin (n+t)) (hi : i.val < d.r t) :
    d.perm g (t+1) ht i.castSucc = (d.perm g t (by omega) i).castSucc := by
  apply ((d.perm g (t+1) ht).eq_symm_apply).mp
  symm
  apply Fin.ext
  have hcarry := d.carry g (Nat.le_succ t) ht (d.perm g t (by omega) i)
    (d.perm g t (by omega) i).castSucc rfl
  simpa only [Equiv.symm_apply_apply, if_pos hi, Fin.val_castSucc] using hcarry

theorem perm_old_increasing (inc : OldIncreasing (d.r 0) g)
    (t : ℕ) (ht : t ≤ h) : OldIncreasing (d.r t) (d.perm g t ht) := by
  induction t with
  | zero => exact inc
  | succ t ih =>
    intro i j lt hj
    have step := d.step t ht
    have fit := d.fits (show t ≤ h by omega)
    have hi : i.val < d.r t := by omega
    let a : Fin (n+t) := ⟨i.val,by omega⟩
    have ha : i = a.castSucc := rfl
    rw [ha,d.perm_step_active g ht a hi]
    by_cases hj' : j.val < d.r t
    · let b : Fin (n+t) := ⟨j.val,by omega⟩
      have hb : j = b.castSucc := rfl
      rw [hb,d.perm_step_active g ht b hj']
      exact Fin.castSucc_lt_castSucc_iff.mpr (ih (by omega) a b lt hj')
    · have hstep : d.r (t+1) = d.r t + 1 := by omega
      have he : j = ⟨d.r t,by omega⟩ := Fin.ext (show j.val = d.r t by omega)
      have last : d.perm g (t+1) ht ⟨d.r t,by omega⟩ = Fin.last (n+t) :=
        d.perm_old g ht (Fin.last t) hstep
      rw [he,last]
      exact Fin.castSucc_lt_last _

end Fourier.Young.SignedInduction.Stream

namespace Fourier.Young.Cut

open SignedInduction.Stream

variable {n M r : ℕ}

theorem base_injective : Function.Injective (base (n := M) (k := r)) := by
  intro a b eq
  exact (Prod.mk.inj ((pack M r).injective (show pack M r (a,1) = pack M r (b,1) from eq))).1

theorem base_old_increasing (a : Mask M r) : OldIncreasing M (base a) := by
  intro i j lt hj
  exact slots_increasing a (show (⟨i.val,by omega⟩ : Fin M) < ⟨j.val,hj⟩ from lt)

/-- Read the pending deletion ranks directly from a permutation at an
equal rank. This definition does not require an ordering witness. -/
def readMask (e : n = M+r) (g : GroupN n) : Mask M r :=
  ((pack M r).symm (recast e g)).1

theorem base_readMask (e : n = M+r) (g : GroupN n) (inc : OldIncreasing M g) :
    base (readMask e g) = recast e g := by
  let p : GroupN M := ((pack M r).symm (recast e g)).2
  have decomp : pack M r (readMask e g,p) = recast e g :=
    (pack M r).apply_symm_apply _
  have mono : StrictMono p := by
    intro i j lt
    apply (slots_increasing (readMask e g)).lt_iff_lt.mp
    rw [← active,← active,decomp]
    exact inc.recast e (i.castAdd r) (j.castAdd r) lt j.isLt
  have hp : p = 1 := Equiv.ext fun i => le_antisymm (mono.le_id i) (mono.id_le i)
  rw [hp] at decomp
  exact decomp

theorem existsUnique_base (e : n = M+r) (g : GroupN n) (inc : OldIncreasing M g) :
    ∃! a : Mask M r, base a = recast e g :=
  ⟨readMask e g,base_readMask e g inc,
    fun _ hg => base_injective (hg.trans (base_readMask e g inc).symm)⟩

theorem existsUnique_base_of_increasing (e : n = M+r) (g : GroupN n) (inc : Increasing M g) :
    ∃! a : Mask M r, base a = recast e g :=
  existsUnique_base e g inc.old

theorem existsUnique_base_iff (e : n = M+r) (g : GroupN n) :
    (∃! a : Mask M r, base a = recast e g) ↔ OldIncreasing M g := by
  refine ⟨?_, existsUnique_base e g⟩
  rintro ⟨a,ha,_⟩
  subst n
  change base a = g at ha
  rw [← ha]
  exact base_old_increasing a

/-- Every intermediate stream cut has a canonical mask, without
hypotheses on the pending block of the initial permutation. -/
theorem stream_existsUnique_base {h t : ℕ} (d : SignedInduction.Stream n h M)
    (g : GroupN n) (inc : OldIncreasing (d.r 0) g) (ht : t ≤ h)
    (e : n+t = d.r t+r) :
    ∃! a : Mask (d.r t) r, base a = recast e (d.perm g t ht) :=
  existsUnique_base e _ (d.perm_old_increasing g inc t ht)

end Fourier.Young.Cut

namespace Fourier.DiagramWindow.InputStrip.Placement
open Young Young.SignedInduction.Stream Young.Cut

variable {m n k h M r : ℕ} (start : m ≤ n) (len : M = m+k) (g : GroupN n)
  (p : Placement k h)

theorem run_old_increasing (inc : OldIncreasing m g) :
    OldIncreasing M (run start len g p) := by
  have initial : OldIncreasing ((flow start len p).r 0) g := by
    simpa only [flow,count_zero,Nat.add_zero] using inc
  have final := (flow start len p).perm_old_increasing g initial h le_rfl
  rw [(flow start len p).finish] at final
  exact final

theorem run_increasing (inc : Increasing m g) :
    Increasing M (run start len g p) := by
  have initial : Increasing ((flow start len p).r 0) g := by
    simpa only [flow,count_zero,Nat.add_zero] using inc
  have final := (flow start len p).perm_increasing g initial h le_rfl
  rw [(flow start len p).finish] at final
  exact final

theorem base_readMask_run (e : n+h = M+r) (inc : OldIncreasing m g) :
    base (readMask e (run start len g p)) = recast e (run start len g p) :=
  base_readMask e _ (run_old_increasing start len g p inc)

theorem run_existsUnique_base (e : n+h = M+r) (inc : OldIncreasing m g) :
    ∃! a : Mask M r, base a = recast e (run start len g p) :=
  existsUnique_base e _ (run_old_increasing start len g p inc)

theorem run_existsUnique_base_of_increasing (e : n+h = M+r) (inc : Increasing m g) :
    ∃! a : Mask M r, base a = recast e (run start len g p) :=
  run_existsUnique_base start len g p e inc.old

/-- In particular, the incoming suffix can be any named cut assignment. -/
theorem run_base_existsUnique {l : ℕ} (a : Mask m l) (len : M = m+k)
    (p : Placement k h) (e : m+l+h = M+r) :
    ∃! b : Mask M r, base b = recast e (run (Nat.le_add_right m l) len (base a) p) :=
  run_existsUnique_base _ _ _ _ e (base_old_increasing a)

end Fourier.DiagramWindow.InputStrip.Placement
