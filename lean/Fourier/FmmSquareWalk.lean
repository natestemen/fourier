import Fourier.FmmSquareLaunch
import Fourier.FmmCircuit

/-!
# A single round of amplification for square Cauchy transforms

The two clean-source reflections act on the entire binary label space.
The proof of exact transfer applies to arbitrary superpositions of the
live labels. No promises on unused columns of the walk are needed.
-/

noncomputable section
namespace Fourier.Fmm.Square
open FiniteExterior Amplification CliffordT Real
open scoped Matrix InnerProduct

variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)
    (spare : Fintype.card I < p.K) (r : ℕ) (U V : Type)
    [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V]

theorem amplified (x : Space I) :
    walk (iso (S.R spare r U V) (S.R_iso spare r U V)) (iso (S.L U V) (S.L_iso U V))
      (validIn V x) 1 =
    iso (S.L U V) (S.L_iso U V) (validIn U (S.geom.matrix.toEuclideanLin x)) := by
  apply walk_exact _ _ _ _ (π / 6)
  · rw [project _ _ _ _ _ _ (S.cross spare r U V),block_valid]
  · have e := congrArg Matrix.conjTranspose (S.cross spare r U V)
    rw [Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose,
      Matrix.conjTranspose_smul,Complex.star_def,Complex.conj_ofReal,
      Matrix.fromBlocks_conjTranspose] at e
    simp only [Matrix.conjTranspose_zero] at e
    rw [project _ _ _ _ _ _ e,block_valid,compose,S.orthogonal.1]
    simp [Matrix.toEuclideanLin]
  · push_cast
    ring
  · rw [Real.cos_pi_div_six]
    positivity

variable {U V : Type} [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V]
    {n s t : ℕ} (u : Fin n) (hs : s ≤ n) (ht : t ≤ n)
    (P A Q : Circuit n)
    (W : Space (Room I U V) →ₗᵢ[ℂ] State n)
    (e : Space (I ⊕ V) ≃ₗᵢ[ℂ] State s) (f : Space (I ⊕ U) ≃ₗᵢ[ℂ] State t)

/-- P and Q split the two success flags. A is the star circuit
conditioned on the success flag. It can have a different input
encoding from its output encoding. -/
theorem circuit (W₀ : Space (Room I U V) →ₗᵢ[ℂ] State n)
    {η δ ε : ℝ} (hη : 0 ≤ η) (hδ : 0 ≤ δ) (hε : 0 ≤ ε)
    (hr : ∀ z, dist (eval P (Source.embed hs (e z))) (W₀ ((S.prep U V).toEuclideanLin z))
      ≤ η*‖z‖)
    (ha : ∀ y, dist (eval A (W₀ y)) (W ((S.liveStar spare r U V).toEuclideanLin y))
      ≤ δ*‖y‖)
    (hl : ∀ z, dist (eval Q (Source.embed ht (f z))) (W ((S.L U V).toEuclideanLin z))
      ≤ ε*‖z‖)
    (x : Space I) :
    dist (eval (Source.particle u s t (P ++ A) Q 1)
        (Source.extend n (Source.embed hs (e (validIn V x)))))
      (Source.extend n (Source.embed ht (f (validIn U (S.geom.matrix.toEuclideanLin x)))))
      ≤ 5*(η+δ+ε)*‖x‖ := by
  rw [show (5:ℝ) = 4*↑(1:ℕ)+1 by norm_num,←norm_validIn (B := V) x,←e.norm_map (validIn V x)]
  apply Source.particle_error u hs ht (P ++ A) Q
    (A := encoded W e (iso _ (S.R_iso spare r U V)))
    (J := encoded W f (iso _ (S.L_iso U V))) (add_nonneg hη hδ) hε
  · intro y
    obtain ⟨z,rfl⟩ := e.surjective y
    rw [encoded_apply,e.norm_map,eval_append,add_mul]
    change dist _ (W ((S.R spare r U V).toEuclideanLin z)) ≤ _
    rw [R,← compose]
    refine (dist_triangle _ (eval A (W₀ ((S.prep U V).toEuclideanLin z))) _).trans
      (add_le_add ?_ ?_)
    · rw [(eval A).isometry.dist_eq]
      exact hr z
    · have h := ha ((S.prep U V).toEuclideanLin z)
      have hnorm : ‖(S.prep U V).toEuclideanLin z‖ = ‖z‖ :=
        (iso _ (S.prep_iso U V)).norm_map z
      rwa [hnorm] at h
  · intro y
    obtain ⟨z,rfl⟩ := f.surjective y
    rw [encoded_apply,f.norm_map]
    exact hl z
  · rw [encoded_walk,S.amplified spare r U V,encoded_apply]

theorem price :
    (Source.particle u s t (P ++ A) Q 1).length ≤
      3*(P.length+A.length+Q.length)+2*(60*n+91) ∧ n + Source.scratch n = 3*n+3 := by
  exact ⟨by simpa using Source.price u s t (P ++ A) Q 1,by unfold Source.scratch; omega⟩

end Fourier.Fmm.Square
