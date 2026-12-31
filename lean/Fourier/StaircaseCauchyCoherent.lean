import Fourier.StaircaseCauchyCost

/-!
# Coherent error on the record register

The records can carry different geometries and different degrees.
Each error stays in its own record sector, including all synthesis
garbage. Orthogonality charges the worst error once for the whole sum.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Control
variable {q r : ℕ} {I : Type} [Fintype I] (v : I ↪ Bits r)

omit [Fintype I] in
theorem apart_record {b : Bits (q+r)} {i j : I}
    (e : b ∈ Set.range (attach (v i) q)) (f : b ∈ Set.range (attach (v j) q)) :
    i = j := by
  obtain ⟨x,rfl⟩ := e
  obtain ⟨y,h⟩ := f
  apply v.injective
  funext t
  simpa only [attach,Function.Embedding.coeFn_mk,Fin.append_right] using
    congrFun h.symm (Fin.natAdd q t)

theorem norm_sum (x : I → State q) :
    ‖∑ i, embed (v i) q (x i)‖^2 = ∑ i, ‖x i‖^2 := by
  have e (i : I) : ‖x i‖^2 = ∑ b, ‖embed (v i) q (x i) b‖^2 := by
    rw [← EuclideanSpace.norm_sq_eq,LinearIsometry.norm_map]
  rw [EuclideanSpace.norm_sq_eq]
  simp only [WithLp.ofLp_sum,Finset.sum_apply,e]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro b _
  by_cases h : ∃ i, b ∈ Set.range (attach (v i) q)
  · obtain ⟨i,h⟩ := h
    have off (j : I) (ne : j ≠ i) : embed (v j) q (x j) b = 0 :=
      Code.outside _ _ _ (fun eq => ne (apart_record v eq h))
    rw [Finset.sum_eq_single i,Finset.sum_eq_single i]
    · intro j _ ne
      simp [off j ne]
    · simp
    · exact fun j _ ne => off j ne
    · simp
  · push Not at h
    simp [embed,Code.outside _ _ b (h _)]

theorem combine (G : Circuit (q+r)) (U : I → Circuit q) (x y : I → State q)
    (ctrl : ∀ i, Runs (v i) G (U i)) {δ : ℝ} (nn : 0 ≤ δ)
    (bound : ∀ i, dist (eval (U i) (x i)) (y i) ≤ δ * ‖x i‖) :
    dist (eval G (∑ i, embed (v i) q (x i))) (∑ i, embed (v i) q (y i)) ≤
      δ * ‖∑ i, embed (v i) q (x i)‖ := by
  rw [dist_eq_norm_sub,map_sum,← Finset.sum_sub_distrib]
  have e (i : I) := ctrl i (x i)
  simp only [e,← map_sub]
  apply le_of_sq_le_sq _ (by positivity)
  rw [norm_sum,mul_pow,norm_sum,Finset.mul_sum]
  apply Finset.sum_le_sum
  intro i _
  rw [← dist_eq_norm_sub,← mul_pow]
  exact pow_le_pow_left₀ dist_nonneg (bound i) _

end Control
end Fourier.Staircase.Cauchy
