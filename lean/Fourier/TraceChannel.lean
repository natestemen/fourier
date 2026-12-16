import Fourier.Observable
import Fourier.Amplification
import Fourier.SweepCircuit
import Mathlib.LinearAlgebra.Trace

/-!
# Trace-norm error with a reference and discarded work

We use the operator-dual definition of trace norm in finite dimension.
Inputs are arbitrary complex linear operators. Neither positivity nor a
decomposition of bounded dyad weight is required.
-/

noncomputable section
namespace Fourier.TraceChannel

open ContinuousLinearMap Observable
open scoped Classical InnerProduct

variable {E F : Type*}
  [NormedAddCommGroup E] [InnerProductSpace ℂ E] [FiniteDimensional ℂ E]
  [NormedAddCommGroup F] [InnerProductSpace ℂ F] [FiniteDimensional ℂ F]

/-- The functional `O ↦ tr(O X)` on operator-normed observables. -/
def dual (X : E →ₗ[ℂ] E) : (E →L[ℂ] E) →L[ℂ] ℂ :=
  LinearMap.toContinuousLinearMap {
    toFun := fun O => LinearMap.trace ℂ E (O.toLinearMap ∘ₗ X)
    map_add' := by
      intro O P
      rw [coe_add, LinearMap.add_comp, map_add]
    map_smul' := by
      intro c O
      rw [coe_smul, LinearMap.smul_comp, map_smul]
      rfl }

/-- The trace norm, defined by duality against the operator norm. -/
def traceNorm (X : E →ₗ[ℂ] E) : ℝ := ‖dual X‖

theorem dual_apply (X : E →ₗ[ℂ] E) (O : E →L[ℂ] E) :
    dual X O = LinearMap.trace ℂ E (O.toLinearMap ∘ₗ X) := rfl

theorem dual_sub (X Y : E →ₗ[ℂ] E) (O : E →L[ℂ] E) :
    dual (X-Y) O = dual X O - dual Y O := by
  simp only [dual_apply, LinearMap.comp_sub, map_sub]

/-- Exact unit-ball characterization, with the trace written explicitly. -/
theorem unit_iff (X : E →ₗ[ℂ] E) :
    traceNorm X ≤ 1 ↔ ∀ O : E →L[ℂ] E, ‖O‖ ≤ 1 →
      ‖LinearMap.trace ℂ E (O.toLinearMap ∘ₗ X)‖ ≤ 1 := by
  constructor
  · intro h O hO
    exact ((dual X).le_of_opNorm_le h O).trans ((one_mul _).le.trans hO)
  · intro h
    apply (dual X).opNorm_le_bound zero_le_one
    intro O
    by_cases hz : O = 0
    · simp [hz]
    have hn : ‖O‖ ≠ 0 := norm_ne_zero_iff.mpr hz
    have hh : ‖(‖O‖:ℂ)⁻¹ • O‖ ≤ 1 := by
      rw [norm_smul, norm_inv, Complex.norm_of_nonneg (norm_nonneg _), inv_mul_cancel₀ hn]
    have hq : ‖dual X ((‖O‖:ℂ)⁻¹ • O)‖ ≤ 1 := h _ hh
    rw [map_smul, norm_smul, norm_inv, Complex.norm_of_nonneg (norm_nonneg _),
      inv_mul_le_iff₀ (norm_pos_iff.mpr hz), mul_one] at hq
    simpa only [one_mul] using hq

variable [CompleteSpace E] [CompleteSpace F]

/-- Schrödinger channel of a clean isometric embedding. -/
def send (V : E →ₗᵢ[ℂ] F) : (E →ₗ[ℂ] E) →ₗ[ℂ] (F →ₗ[ℂ] F) where
  toFun X := (V.toLinearMap ∘ₗ X) ∘ₗ ((V.toContinuousLinearMap)†).toLinearMap
  map_add' X Y := by ext x; simp
  map_smul' c X := by ext x; simp

/-- The Heisenberg observable on the clean domain. -/
def pull (V : E →ₗᵢ[ℂ] F) (O : F →L[ℂ] F) :=
  (V.toContinuousLinearMap)† ∘L O ∘L V.toContinuousLinearMap

theorem dual_send (V : E →ₗᵢ[ℂ] F) (X : E →ₗ[ℂ] E) (O : F →L[ℂ] F) :
    dual (send V X) O = dual X (pull V O) := by
  exact LinearMap.trace_comp_comm' (R := ℂ) ((V.toContinuousLinearMap)†).toLinearMap
    (O.toLinearMap ∘ₗ (V.toLinearMap ∘ₗ X))

variable {ε : ℝ} {V U : E →ₗᵢ[ℂ] F}

omit [FiniteDimensional ℂ E] [FiniteDimensional ℂ F] in
theorem pull_error (hε : 0 ≤ ε)
    (h : ∀ x, dist (V x) (U x) ≤ ε / 2 * ‖x‖) (O : F →L[ℂ] F) :
    ‖pull V O - pull U O‖ ≤ ε * ‖O‖ := by
  let v := V.toContinuousLinearMap
  let u := U.toContinuousLinearMap
  have hn : ‖v-u‖ ≤ ε/2 := by
    apply (v-u).opNorm_le_bound (by positivity)
    intro x
    simpa only [dist_eq_norm_sub] using h x
  have ha : ‖v† - u†‖ ≤ ε/2 := by rw [← map_sub, LinearIsometryEquiv.norm_map]; exact hn
  have hv : ‖v‖ ≤ 1 := V.norm_toContinuousLinearMap_le
  have hu : ‖u†‖ ≤ 1 := by
    rw [LinearIsometryEquiv.norm_map]
    exact U.norm_toContinuousLinearMap_le
  have split : pull V O - pull U O =
      (v† - u†) ∘L (O ∘L v) + u† ∘L (O ∘L (v-u)) := by
    change v† ∘L (O ∘L v) - u† ∘L (O ∘L u) = _
    rw [sub_comp, comp_sub, comp_sub, sub_add_sub_cancel]
  have ho : ‖O ∘L v‖ ≤ ‖O‖ :=
    (opNorm_comp_le _ _).trans (mul_le_of_le_one_right (norm_nonneg _) hv)
  rw [split]
  apply (norm_add_le _ _).trans
  apply le_trans (add_le_add ((opNorm_comp_le _ _).trans
    (mul_le_mul ha ho (norm_nonneg _) (by positivity)))
    ((opNorm_comp_le _ _).trans (mul_le_of_le_one_left (norm_nonneg _) hu)))
  apply le_trans (add_le_add le_rfl ((opNorm_comp_le _ _).trans
    (mul_le_mul_of_nonneg_left hn (norm_nonneg O))))
  exact le_of_eq (by ring)

theorem channel (hε : 0 ≤ ε) (h : ∀ x, dist (V x) (U x) ≤ ε / 2 * ‖x‖)
    (X : E →ₗ[ℂ] E) : traceNorm (send V X - send U X) ≤ ε * traceNorm X := by
  unfold traceNorm
  refine (dual (send V X - send U X)).opNorm_le_bound (mul_nonneg hε (norm_nonneg (dual X))) ?_
  intro O
  rw [dual_sub, dual_send, dual_send, ← map_sub]
  apply ((dual X).le_opNorm _).trans
  exact (mul_le_mul_of_nonneg_left (pull_error hε h O) (norm_nonneg _)).trans_eq
    (by ring)

section Discard
variable (ι : Type*) [Fintype ι]

/-- Attach one work symbol on a ket. -/
def ket (i : ι) : F →ₗ[ℂ] WithWork ι F where
  toFun x := PiLp.single 2 i x
  map_add' x y := by
    ext j
    simp only [PiLp.single_apply, PiLp.add_apply]
    split <;> simp
  map_smul' c x := by
    ext j
    simp only [PiLp.single_apply, PiLp.smul_apply, RingHom.id_apply]
    split <;> simp

def bra (i : ι) : WithWork ι F →ₗ[ℂ] F := PiLp.projₗ 2 (fun _ : ι => F) i

/-- The partial trace sums the diagonal work blocks of the output
operator. The work need not be clean or separable in that output. -/
def discard : (WithWork ι F →ₗ[ℂ] WithWork ι F) →ₗ[ℂ] (F →ₗ[ℂ] F) where
  toFun X := ∑ i, (bra ι i ∘ₗ X) ∘ₗ ket ι i
  map_add' X Y := by
    ext x
    simp only [LinearMap.sum_apply, LinearMap.comp_apply, LinearMap.add_apply, map_add,
      Finset.sum_add_distrib]
  map_smul' c X := by
    ext x
    simp only [LinearMap.sum_apply, LinearMap.comp_apply, LinearMap.smul_apply, map_smul,
      RingHom.id_apply, Finset.smul_sum]

omit [CompleteSpace F] in
theorem dual_discard (X : WithWork ι F →ₗ[ℂ] WithWork ι F) (O : F →L[ℂ] F) :
    dual (discard ι X) O = dual X (Observable.lift ι O) := by
  let pieces (i : ι) := O.toLinearMap ∘ₗ bra ι i ∘ₗ X
  have h1 : O.toLinearMap ∘ₗ discard ι X = ∑ i, pieces i ∘ₗ ket ι i := by
    ext x
    simp [discard, pieces, LinearMap.sum_apply]
  have h2 : (Observable.lift ι O).toLinearMap ∘ₗ X = ∑ i, ket ι i ∘ₗ pieces i := by
    ext x j
    rw [LinearMap.sum_apply, WithLp.ofLp_sum, Finset.sum_apply]
    change O ((X x) j) = ∑ i, (PiLp.single 2 i (O ((X x) i))) j
    simp [PiLp.single_apply]
  rw [dual_apply, dual_apply, h1, h2, map_sum, map_sum]
  exact Finset.sum_congr rfl fun i _ => LinearMap.trace_comp_comm' _ _

omit [CompleteSpace F] in
theorem discard_contract (X : WithWork ι F →ₗ[ℂ] WithWork ι F) :
    traceNorm (discard ι X) ≤ traceNorm X := by
  unfold traceNorm
  refine (dual (discard ι X)).opNorm_le_bound (norm_nonneg (dual X)) ?_
  intro O
  rw [dual_discard]
  exact ((dual X).le_opNorm _).trans
    (mul_le_mul_of_nonneg_left (lift_norm_le ι O) (norm_nonneg _))

theorem reduced {A B : E →ₗᵢ[ℂ] WithWork ι F} (hε : 0 ≤ ε)
    (h : ∀ x, dist (A x) (B x) ≤ ε / 2 * ‖x‖) (X : E →ₗ[ℂ] E) :
    traceNorm (discard ι (send A X) - discard ι (send B X)) ≤ ε * traceNorm X := by
  rw [← map_sub]
  exact (discard_contract ι _).trans (channel hε h X)

end Discard

section Reference
variable (ι R : Type*) [Fintype ι] [Fintype R]

/-- Tensor with an untouched reference in its coordinate basis, keeping
the discarded work index outermost. -/
def amplify (A : E →ₗᵢ[ℂ] WithWork ι F) :
    WithWork R E →ₗᵢ[ℂ] WithWork ι (WithWork R F) where
  toFun x := WithLp.toLp 2 (fun i => WithLp.toLp 2 (fun r => A (x r) i))
  map_add' x y := by
    ext i r
    change (A (x.ofLp r + y.ofLp r)).ofLp i = _
    rw [map_add]
    rfl
  map_smul' c x := by
    ext i r
    change (A (c • x.ofLp r)).ofLp i = _
    rw [map_smul]
    rfl
  norm_map' x := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [PiLp.norm_sq_eq_of_L2, PiLp.norm_sq_eq_of_L2]
    simp_rw [PiLp.norm_sq_eq_of_L2 (fun _ : R => F)]
    rw [Finset.sum_comm]
    refine Finset.sum_congr rfl (fun r _ => ?_)
    exact (PiLp.norm_sq_eq_of_L2 _ (A (x r))).symm.trans (by rw [A.norm_map])

omit [CompleteSpace E] [CompleteSpace F] [FiniteDimensional ℂ E] [FiniteDimensional ℂ F] in
theorem amplify_error {A B : E →ₗᵢ[ℂ] WithWork ι F} (hε : 0 ≤ ε)
    (h : ∀ x, dist (A x) (B x) ≤ ε / 2 * ‖x‖) (x : WithWork R E) :
    dist (amplify ι R A x) (amplify ι R B x) ≤ ε/2 * ‖x‖ := by
  rw [dist_eq_norm_sub]
  apply le_of_sq_le_sq _ (by positivity)
  rw [PiLp.norm_sq_eq_of_L2, mul_pow, PiLp.norm_sq_eq_of_L2, Finset.mul_sum]
  simp_rw [PiLp.norm_sq_eq_of_L2 (fun _ : R => F)]
  rw [Finset.sum_comm]
  apply Finset.sum_le_sum
  intro r _
  rw [← mul_pow]
  have hh := pow_le_pow_left₀ dist_nonneg (h (x r)) 2
  rw [dist_eq_norm_sub, PiLp.norm_sq_eq_of_L2] at hh
  exact hh

/-- The diamond-distance upper bound in dual trace-norm convention.
For every finite reference dimension take the induced trace norm of
the difference of the two channels, each with its work discarded. -/
def DiamondLE (A B : E →ₗᵢ[ℂ] WithWork ι F) (ε : ℝ) : Prop :=
  ∀ (m : ℕ) (X : WithWork (Fin m) E →ₗ[ℂ] WithWork (Fin m) E),
    traceNorm (discard ι (send (amplify ι (Fin m) A) X) -
      discard ι (send (amplify ι (Fin m) B) X)) ≤ ε * traceNorm X

theorem diamond {A B : E →ₗᵢ[ℂ] WithWork ι F} (hε : 0 ≤ ε)
    (h : ∀ x, dist (A x) (B x) ≤ ε / 2 * ‖x‖) : DiamondLE ι A B ε :=
  fun m => reduced ι hε (amplify_error ι (Fin m) hε h)

end Reference

open Hybrid Young

/-- Metric isometry alone would also allow conjugation. This hypothesis
specifies the complex linear action of each actual quantum operation. -/
def PhysicalLinear (s : Step E) : Prop :=
  ∃ V : E ≃ₗᵢ[ℂ] E, ∀ x, V x = s.physical x

omit [FiniteDimensional ℂ E] [CompleteSpace E] in
theorem linear_run {ss : List (Step E)} (h : ∀ t ∈ ss, PhysicalLinear t) :
    ∃ V : E ≃ₗᵢ[ℂ] E, ∀ x, V x = run ss x := by
  induction ss with
  | nil => exact ⟨LinearIsometryEquiv.refl ℂ E, fun _ => rfl⟩
  | cons t ts ih =>
    obtain ⟨A,hA⟩ := h t List.mem_cons_self
    obtain ⟨B,hB⟩ := ih (fun z hz => h z (List.mem_cons_of_mem _ hz))
    refine ⟨A.trans B, fun x => ?_⟩
    change B (A x) = run ts (t.physical x)
    rw [hB, hA]

/-- A single basis-and-budget certificate gives both channel bounds
for *all* extra reference dimensions. The same actual circuit is used
in reverse. The ideal clean encodings and the retained/work split are
those chosen in the hypotheses. -/
theorem batched_diamond {ι : Type*} [Fintype ι] {R : Type} [Fintype R]
    {n peak : ℕ} {A B : ℝ} {price : Step (WithWork ι F) → ℕ}
    {ss : List (Step (WithWork ι F))} {groups : List (List (Step (WithWork ι F)))}
    {input : EuclideanSpace ℂ (Input n R) →ₗᵢ[ℂ] WithWork ι F}
    {output : EuclideanSpace ℂ (Output n R) →ₗᵢ[ℂ] WithWork ι F}
    (hA : 0 ≤ A) (hB : 0 ≤ B) (hε : 0 < ε)
    (bills : Billed n (bits ε) A B price [⟨.grid, n⟩] groups [] ss peak)
    (lin : ∀ t ∈ ss, LinearOnPromise t) (sectors : Cut.Sectors ss input output)
    (phys : ∀ t ∈ ss, PhysicalLinear t) :
    Guarantee n (bits ε) groups.length (gateConstant A) (spaceConstant B) price ss peak ε ∧
    ∃ V : WithWork ι F ≃ₗᵢ[ℂ] WithWork ι F, (∀ x, V x = run ss x) ∧
      DiamondLE ι (V.toLinearIsometry.comp input)
        (output.comp (unitary (R := R) (canonical n)).toLinearIsometry) ε ∧
      DiamondLE ι (V.symm.toLinearIsometry.comp output)
        (input.comp (unitary (R := R) (canonical n)).symm.toLinearIsometry) ε := by
  obtain ⟨hg, hf, hi⟩ := Cut.batched_of_slices hA hB hε bills lin sectors
  obtain ⟨V, hV⟩ := linear_run phys
  refine ⟨hg, V, hV, diamond ι hε.le ?_, diamond ι hε.le ?_⟩
  · intro x
    have hx := hf x
    rw [← hV] at hx
    exact hx
  · intro y
    have he : V.symm (output y) = (run ss).symm (output y) := by
      apply V.injective
      rw [V.apply_symm_apply, hV, IsometryEquiv.apply_symm_apply]
    have hy := hi y
    rw [← he] at hy
    exact hy

section Clean
variable {ι : Type*} [Fintype ι]

/-- Embed the retained system with a fixed clean work label. -/
def clean (i : ι) : F →ₗᵢ[ℂ] WithWork ι F where
  toLinearMap := ket ι i
  norm_map' x := PiLp.norm_single 2 (fun _ : ι => F) i x

omit [FiniteDimensional ℂ F] in
theorem discard_clean (i : ι) (Y : F →ₗ[ℂ] F) :
    discard ι (send (clean i) Y) = Y := by
  let J : F →ₗᵢ[ℂ] WithWork ι F := clean i
  ext x
  change (∑ j, (bra ι j ∘ₗ send J Y) ∘ₗ ket ι j) x = _
  rw [LinearMap.sum_apply, Finset.sum_eq_single i]
  · have he : ((J.toContinuousLinearMap)†) (J x) = x :=
      DFunLike.congr_fun J.adjoint_comp_self x
    change (PiLp.single (β := fun _ : ι => F) 2 i (Y (((J.toContinuousLinearMap)†) (J x)))).ofLp i = Y x
    rw [he, PiLp.single_apply, if_pos rfl]
  · intro j _ hj
    change (PiLp.single (β := fun _ : ι => F) 2 i (Y (((J.toContinuousLinearMap)†) (ket ι j x)))).ofLp j = 0
    rw [PiLp.single_apply, if_neg hj]
  · simp

omit [FiniteDimensional ℂ E] [FiniteDimensional ℂ F] in
theorem discard_clean_map (i : ι) (A : E →ₗᵢ[ℂ] F) (X : E →ₗ[ℂ] E) :
    discard ι (send ((clean i).comp A) X) = send A X := by
  have h : send ((clean i).comp A) X = send (clean i) (send A X) := by
    let J : F →ₗᵢ[ℂ] WithWork ι F := clean i
    apply LinearMap.ext
    intro x
    change J (A (X (((J.toContinuousLinearMap ∘L A.toContinuousLinearMap)†) x))) = _
    rw [adjoint_comp]
    rfl
  rw [h, discard_clean]

/-- The comparison after discard is to the actual ideal channel when
its output has a clean ancilla. No corresponding condition on `A`. -/
theorem reduced_clean (i : ι) (A : E →ₗᵢ[ℂ] WithWork ι F) (B : E →ₗᵢ[ℂ] F)
    (hε : 0 ≤ ε) (h : ∀ x, dist (A x) (clean i (B x)) ≤ ε/2 * ‖x‖)
    (X : E →ₗ[ℂ] E) :
    traceNorm (discard ι (send A X) - send B X) ≤ ε * traceNorm X := by
  have hh := reduced ι (A := A) (B := (clean i).comp B) hε h X
  rw [discard_clean_map] at hh
  exact hh

end Clean

end Fourier.TraceChannel
