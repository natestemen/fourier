import Fourier.StaircaseCauchyCylinder

/-!
# Simultaneous sampling over all descriptor and source labels

The input to the prefix walk is a linear combination of seeds. The
coefficients can be arbitrary, including phases. The norm in the error
bound is that of this input, so no count of descriptors occurs here.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect

variable {a : Plan} {n h g m k c : ℕ} {Z T I : Type} [Fintype Z] [Fintype I]
    (tree : Tree n (a.d+1) Z)
    (b : I → Bits n) (coeff : I → ℂ) (v : I → Z → ℝ)

def supported (w : Fin (a.d+1) ↪ Fin n) (x : Bits n) :=
  ∑ i, coeff i * if erase w x = b i then (1:ℂ) else 0

def initialState := ∑ i, coeff i • ket (b i)
def sampled := ∑ i, coeff i • packet tree (b i) (v i)

variable (blank : ∀ i j, b i (tree.wire j) = false)
    (agree : ∀ i x, erase tree.wire x = b i → tree.weight x = v i)

include blank in
omit [Fintype Z] in
theorem input_formula :
    initialState b coeff = clean tree (supported (a := a) b coeff tree.wire) := by
  ext x
  simp only [initialState,WithLp.ofLp_sum,Finset.sum_apply,PiLp.smul_apply,smul_eq_mul,
    clean,WithLp.ofLp_toLp,supported,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [seed_value tree (b i) (blank i)]
  split <;> simp [mul_comm]

include blank agree in
theorem output_formula :
    sampled tree b coeff v = stage tree (supported (a := a) b coeff tree.wire) 0 := by
  ext x
  simp only [sampled,WithLp.ofLp_sum,Finset.sum_apply,PiLp.smul_apply,smul_eq_mul,
    stage,WithLp.ofLp_toLp,supported,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro i _
  rw [packet_value tree (b i) (blank i) x (v i) (agree i x)]
  split <;> simp [mul_comm]

variable (A : Layer m c k h a.d a.R g) (r : Route n a.d g)
    (D : T → Dictionary h a.d) (P : Dictionary h a.d) (t : T)
    (cert : Lane.Certified a r (D t) P A.side tree)
    (enabled : ∀ i, b i r.enabled = !(Lane.failure a r (D t) P A.side (b i)))

include cert enabled in
theorem enabled_support (x : Bits n) (hx : supported (a := a) b coeff tree.wire x ≠ 0) :
    x r.enabled = !(Lane.failure a r (D t) P A.side x) := by
  have live : ∃ i, erase tree.wire x = b i := by
    by_contra! dead
    exact hx (by simp [supported,dead])
  obtain ⟨i,hi⟩ := live
  have e := enabled i
  rw [cert.wire] at hi
  rw [← hi,erase_other _ _ r.noEnable] at e
  simpa only [Lane.failure,Guard.failed,(erase_command (a := a) r x).1,
    (erase_command (a := a) r x).2] using e

include blank agree cert enabled in
theorem sample_error :
    dist ((A.walk a r D t).toEuclideanLin (initialState b coeff)) (sampled tree b coeff v) ≤
      ((a.d:ℝ)+1)*Fmm.Gate.allowance a*‖initialState b coeff‖ := by
  rw [input_formula tree b coeff blank,output_formula tree b coeff v blank agree]
  apply prefix_error tree _ _ A r D P t cert
    (enabled_support tree b coeff A r D P t cert enabled)
  intro x i
  simp only [supported,erase_flip]

include blank agree in
theorem sample_norm :
    ‖sampled tree b coeff v‖ = ‖initialState b coeff‖ := by
  rw [input_formula tree b coeff blank,output_formula tree b coeff v blank agree]
  exact stage_norm tree _ (fun _ _ => by simp only [supported,erase_flip]) _ (Nat.zero_le _)

end Fourier.Staircase.Cauchy
