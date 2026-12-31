import Fourier.StaircaseStripBinding
import Fourier.PermutationColumns

/-!
# The clean output column on a retained data register

The target occupies the last d data bits. A calibration only needs
to agree with the requested tree over the given retained word. This
allows a different strip on each branch of a single unitary.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Column
open CliffordT CliffordT.Digit CliffordT.Rotation CliffordT.Synthesis Fmm FiniteExterior

variable {b d k : ℕ} {a : Plan} {I : Type} [Fintype I]

def line (b d : ℕ) : Fin d ↪ Fin (b+d) :=
  ⟨Fin.natAdd b,fun _ _ he => Fin.ext (by simpa using congrArg Fin.val he)⟩

def headWord (x : Bits (b+d)) : Bits b := x ∘ Fin.castAdd d
def tail (x : Bits (b+d)) : Bits d := x ∘ line b d

theorem split (x : Bits (b+d)) (p : Bits b) (v : Bits d) :
    x = Fin.append p v ↔ headWord x = p ∧ tail x = v := by
  constructor
  · rintro rfl
    exact ⟨funext fun j => Fin.append_left _ _ j,funext fun j => Fin.append_right _ _ j⟩
  · rintro ⟨rfl,rfl⟩
    funext j
    cases j using Fin.addCases with
    | left i => exact (Fin.append_left (headWord x) (tail x) i).symm
    | right i => exact (Fin.append_right (headWord x) (tail x) i).symm

def delta (p : Bits b) (z : Bool) (x : Bits (b+d)) : ℂ :=
  if headWord x = p ∧ z = false then 1 else 0

theorem fixed (x : Bits (b+d)) (i : Fin d) (v : Bool) :
    headWord (Function.update x (line b d i) v) = headWord x := by
  funext j
  apply Function.update_of_ne
  intro eq
  have h := congrArg Fin.val eq
  simp only [line,Function.Embedding.coeFn_mk,Fin.val_castAdd,Fin.val_natAdd] at h
  omega

variable {q : Fmm.Tree.Lookup a (b+d) d k} (C : q.Calibration)
    (T : Fmm.Tree (b+d) d I) (p : Bits b)
    (ports : T.wire = line b d) (mass : ∀ x, Packet.mass (T.weight x) ≠ 0)
    (correct : ∀ x, headWord x = p → ∀ i, C.angle i x = T.theta i x)

include ports in
omit [Fintype I] in
theorem ready_iff (x : Bits (b+d)) : T.ready d x ↔ tail x = fun _ => false := by
  rw [Fmm.Tree.ready,ports]
  exact ⟨fun h => funext fun i => h i i.isLt,fun h i _ => congrFun h i⟩

include ports correct in
theorem amplitude (x : Bits (b+d)) (z : Bool) :
    sample (Fmm.Tree.Lookup.work a k)
      (C.reference (line b d) (ket _ (Fin.append p (fun _ => false)) false)) x z =
      (T.amplitude 0 x : ℂ) * delta p z x := by
  rw [← ports]
  apply C.prepared T _ z (delta p z) _ _ _ x
  · intro y i v
    simp only [ports,delta,fixed]
  · intro y h i
    exact correct y (by by_contra e; simp [delta,e] at h) i
  · intro y
    simp only [ket_sample,split,Fmm.Tree.initial]
    by_cases h : T.ready d y
    · rw [if_pos h,(ready_iff T ports y).mp h]
      simp [delta]
    · rw [if_neg h,if_neg (fun e => h ((ready_iff T ports y).mpr e.1.2))]
      simp

def output (u : ℕ) (w : I → ℝ) : State (b+d+u+1) :=
  ∑ i, (Packet.sample w i : ℂ) • ket u (Fin.append p (T.label i)) false

theorem clean (u : ℕ) (w : I → ℝ) : Clean (b+d) u (output T p u w) := by
  rw [clean_iff]
  intro x i hi e
  rw [output,WithLp.ofLp_sum,Finset.sum_apply]
  apply Finset.sum_eq_zero
  intro j _
  rw [PiLp.smul_apply,(clean_iff _ _ _).mp
    (ket_clean u (Fin.append p (T.label j)) false) x i hi e,smul_zero]

include ports mass in
theorem result (u : ℕ) (x : Bits (b+d)) (z : Bool) (w : I → ℝ)
    (hw : T.weight x = w) :
    sample u (output T p u w) x z = (T.amplitude 0 x : ℂ) * delta p z x := by
  rw [sample,output,WithLp.ofLp_sum,Finset.sum_apply]
  simp only [PiLp.smul_apply,smul_eq_mul]
  change (∑ i, (Packet.sample w i : ℂ) * sample u (ket u (Fin.append p (T.label i)) false) x z) = _
  have miss : Packet.miss (T.weight x) = 0 := if_neg (mass x)
  by_cases h : ∃ i, tail x = T.label i
  · obtain ⟨i,hi⟩ := h
    rw [Finset.sum_eq_single i]
    · rw [T.finish x i (by rw [ports]; exact hi),miss,zero_mul,add_zero,hw]
      simp [ket_sample,split,hi,delta]
    · intro j _ ne
      simp [ket_sample,split,hi,T.label.injective.ne ne.symm]
    · simp
  · push Not at h
    rw [T.outside x (by rw [ports]; exact h),miss,zero_mul,Complex.ofReal_zero,zero_mul]
    exact Finset.sum_eq_zero fun i _ => by simp [ket_sample,split,h i]

include ports mass correct in
theorem column (K : Routine) (w : I → ℝ) (hw : ∀ x, T.weight x = w) :
    C.reference (line b d) (ket _ (Fin.append p (fun _ => false)) false) =
      output T p (Fmm.Tree.Lookup.work a k) w := by
  apply sample_ext ((C.compiled (line b d) K).exactClean _ (ket_clean _ _ _)) (clean T p _ _)
  intro x z
  rw [amplitude C T p ports correct,result T p ports mass _ x z w (hw x)]

end Fourier.Staircase.Peel.Column
