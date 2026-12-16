import Fourier.SignalWalk

/-!
# A compiled Clifford+T walk for the explicit Cauchy launches

Only the two one-pass preparation errors remain as hypotheses. They
are required on all clean raw columns in operator norm. The word, both
reflections, inverse cleanup, iteration count, sign, transfer through
the physical encoding and the final error follow in this file.
-/

noncomputable section
namespace Fourier.Fmm
open Amplification CliffordT ContinuousLinearMap FiniteExterior
open scoped InnerProduct Matrix

section Encoding
variable {E F H E' F' H' : Type}
  [NormedAddCommGroup E] [InnerProductSpace ℂ E] [CompleteSpace E]
  [NormedAddCommGroup F] [InnerProductSpace ℂ F] [CompleteSpace F]
  [NormedAddCommGroup H] [InnerProductSpace ℂ H] [CompleteSpace H]
  [NormedAddCommGroup E'] [InnerProductSpace ℂ E'] [CompleteSpace E']
  [NormedAddCommGroup F'] [InnerProductSpace ℂ F'] [CompleteSpace F']
  [NormedAddCommGroup H'] [InnerProductSpace ℂ H'] [CompleteSpace H']

def encoded (W : H →ₗᵢ[ℂ] H') (e : E ≃ₗᵢ[ℂ] E') (A : E →ₗᵢ[ℂ] H) :
    E' →ₗᵢ[ℂ] H' := W.comp (A.comp e.symm.toLinearIsometry)

omit [CompleteSpace E] [CompleteSpace E'] [CompleteSpace H] [CompleteSpace H'] in
theorem encoded_apply (W : H →ₗᵢ[ℂ] H') (e : E ≃ₗᵢ[ℂ] E') (A : E →ₗᵢ[ℂ] H) (x : E) :
    encoded W e A (e x) = W (A x) := by
  change W (A (e.symm (e x))) = _
  rw [e.symm_apply_apply]

theorem encoded_refl (W : H →ₗᵢ[ℂ] H') (e : E ≃ₗᵢ[ℂ] E') (A : E →ₗᵢ[ℂ] H) (x : H) :
    Amplification.refl (encoded W e A) (W x) = W (Amplification.refl A x) := by
  have h : (encoded W e A).toContinuousLinearMap = W.toContinuousLinearMap ∘L
      A.toContinuousLinearMap ∘L (e.symm.toContinuousLinearEquiv : E' →L[ℂ] E) := by
    ext z
    rfl
  have hw : ((W.toContinuousLinearMap)†) (W x) = x := DFunLike.congr_fun W.adjoint_comp_self x
  simp only [Amplification.refl,Amplification.proj,h,adjoint_comp,e.symm.adjoint_eq_symm,
    add_apply,sub_apply,comp_apply,one_apply,LinearIsometryEquiv.symm_symm,hw,map_sub,map_add]
  have e' (z : E) : (e.symm.toContinuousLinearEquiv : E' →L[ℂ] E)
      ((e.toContinuousLinearEquiv : E →L[ℂ] E') z) = z := e.symm_apply_apply z
  rw [e']
  rfl

theorem encoded_walk (W : H →ₗᵢ[ℂ] H') (e : E ≃ₗᵢ[ℂ] E') (f : F ≃ₗᵢ[ℂ] F')
    (A : E →ₗᵢ[ℂ] H) (J : F →ₗᵢ[ℂ] H) (x : E) (r : ℕ) :
    walk (encoded W e A) (encoded W f J) (e x) r = W (walk A J x r) := by
  induction r with
  | zero => exact encoded_apply W e A x
  | succ r ih => rw [walk,walk,ih,encoded_refl,encoded_refl,map_neg]

end Encoding

theorem norm_validIn {A B : Type} [Fintype A] [Fintype B] (x : Space A) :
    ‖validIn B x‖ = ‖x‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  simp [EuclideanSpace.norm_sq_eq,validIn]

namespace Geometry
variable {p : Plan} {X Y U V : Type} (G : Geometry p.d X Y)
  [DecidableEq X] [DecidableEq Y] [DecidableEq U] [DecidableEq V]
  [Fintype X] [Fintype Y] [Fintype U] [Fintype V]
  {n s t : ℕ} (u : Fin n) (hs : s ≤ n) (ht : t ≤ n)
  (R L : Circuit n)
  (W : Space (Fin p.J × Raw X Y U V) →ₗᵢ[ℂ] State n)
  (e : Space (Y ⊕ V) ≃ₗᵢ[ℂ] State s) (f : Space (X ⊕ U) ≃ₗᵢ[ℂ] State t)

/-- The launch promises can have unrelated precision. In particular a
synthesis error can be charged separately from the table arithmetic. -/
theorem circuit (orth : G.matrixᴴ * G.matrix = 1)
    {η δ : ℝ} (hη : 0 ≤ η) (hδ : 0 ≤ δ)
    (hr : ∀ z, dist (eval R (Source.embed hs (e z))) (W ((G.R U V).toEuclideanLin z)) ≤ η*‖z‖)
    (hl : ∀ z, dist (eval L (Source.embed ht (f z))) (W ((G.L U V).toEuclideanLin z)) ≤ δ*‖z‖)
    (x : Space Y) :
    dist (eval (Source.particle u s t R L p.rounds)
        (Source.extend n (Source.embed hs (e (validIn V x)))))
      (Source.extend n (Source.embed ht (f (validIn U (G.matrix.toEuclideanLin x)))))
      ≤ (4*(p.rounds:ℝ)+1)*(η+δ)*‖x‖ := by
  rw [←norm_validIn (B := V) x,←e.norm_map (validIn V x)]
  apply Source.particle_error u hs ht R L (A := encoded W e (iso _ (G.R_iso U V orth)))
    (J := encoded W f (iso _ (G.L_iso U V))) hη hδ
  · intro y
    obtain ⟨z,rfl⟩ := e.surjective y
    rw [encoded_apply,e.norm_map]
    exact hr z
  · intro y
    obtain ⟨z,rfl⟩ := f.surjective y
    rw [encoded_apply,f.norm_map]
    exact hl z
  · rw [encoded_walk,G.amplified U V orth,encoded_apply]

/-- The resource-plan constants are obtained with the same clean error
on the two launches. This bound includes the literal inverse launches. -/
theorem circuit_plan (orth : G.matrixᴴ * G.matrix = 1)
    (hr : ∀ z, dist (eval R (Source.embed hs (e z))) (W ((G.R U V).toEuclideanLin z)) ≤
      p.launchError * ‖z‖)
    (hl : ∀ z, dist (eval L (Source.embed ht (f z))) (W ((G.L U V).toEuclideanLin z)) ≤
      p.launchError * ‖z‖)
    {P : ℕ} (pr : R.length ≤ P) (pl : L.length ≤ P) :
    (Source.particle u s t R L p.rounds).length ≤ p.launches*P+2*p.rounds*(60*n+91) ∧
    n + Source.scratch n = 3*n+3 ∧
    ∀ x : Space Y,
    dist (eval (Source.particle u s t R L p.rounds)
        (Source.extend n (Source.embed hs (e (validIn V x)))))
      (Source.extend n (Source.embed ht (f (validIn U (G.matrix.toEuclideanLin x)))))
      ≤ p.particleError*‖x‖ := by
  refine ⟨Source.price_cap pr pl s t p.rounds, by unfold Source.scratch; omega, ?_⟩
  intro x
  have ha : 0 ≤ p.launchError := mul_nonneg (by positivity) (tol_nonneg _)
  apply (G.circuit u hs ht R L W e f orth ha ha hr hl x).trans
  exact le_of_eq (by unfold Plan.particleError; ring)

end Geometry
end Fourier.Fmm
