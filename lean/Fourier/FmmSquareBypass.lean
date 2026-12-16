import Fourier.FmmSquareTags

/-!
# The square walk needs only an unconditional star implementation

The two rejection ports are private. The output encoding for the
right-hand rejection port and the input encoding for the left-hand
one are free choices. Choosing them by transporting through the
actual word makes the action there exact, with zero additional gates.
-/

noncomputable section
namespace Fourier.Fmm.Square
open FiniteExterior CliffordT CliffordT.FlagPair
open scoped Matrix

variable {p : Plan} {I : Type} [Fintype I] [LinearOrder I] (S : Square p I)
    (spare : Fintype.card I < p.K) (r : ℕ)
    {U V : Type} [Fintype U] [Fintype V] [DecidableEq U] [DecidableEq V]
    {n s t : ℕ} (A : Circuit n)
    (E₀ E₁ : Space (Option I) →ₗᵢ[ℂ] State n)
    (F : Space (I ⊕ U) →ₗᵢ[ℂ] State n) (G : Space (I ⊕ V) →ₗᵢ[ℂ] State n)

def start := pack E₀ ((eval A).symm.toLinearIsometry.comp F) G
def finish := pack E₁ F ((eval A).toLinearIsometry.comp G)

theorem first_star (y : Space (Room I U V)) :
    first ((S.liveStar spare r U V).toEuclideanLin y) =
      (S.enlarge spare r).geom.matrix.toEuclideanLin (first y) := by
  simp [liveStar,first,Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.fromBlocks_mulVec,
    Function.comp_def]

theorem second_star (y : Space (Room I U V)) :
    second ((S.liveStar spare r U V).toEuclideanLin y) = second y := by
  simp [liveStar,second,Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.fromBlocks_mulVec,
    Function.comp_def]

theorem star_error {δ : ℝ} (hδ : 0 ≤ δ)
    (ha : ∀ y, dist (eval A (E₀ y))
      (E₁ ((S.enlarge spare r).geom.matrix.toEuclideanLin y)) ≤ δ*‖y‖)
    (y : Space (Room I U V)) :
    dist (eval (appendTag (appendTag A)) (start A E₀ F G y))
      (finish A E₁ F G ((S.liveStar spare r U V).toEuclideanLin y)) ≤ δ*‖y‖ := by
  let z := (S.liveStar spare r U V).toEuclideanLin y
  change dist (eval (appendTag (appendTag A)) (join (join (E₀ (first y)) 0)
      (join ((eval A).symm (F (first (second y)))) (G (second (second y))))))
    (join (join (E₁ (first z)) 0) (join (F (first (second z))) (eval A (G (second (second z)))))) ≤ _
  unfold z
  rw [tagged_run,tagged_run,tagged_run,map_zero,LinearIsometryEquiv.apply_symm_apply,
    S.second_star,S.first_star,dist_join,dist_join]
  exact (ha _).trans (mul_le_mul_of_nonneg_left (norm_first y) hδ)

def leftState (z : Space (I ⊕ U)) : State (n+2) :=
  join (join (E₁ ((accept U S.post).toEuclideanLin z)) 0)
    (join (F ((reject U S.post).toEuclideanLin z)) 0)

def rightState (z : Space (I ⊕ V)) : State (n+2) :=
  join (join (E₀ ((accept V S.pre).toEuclideanLin z)) 0)
    (join 0 (G ((reject V S.pre).toEuclideanLin z)))

omit [DecidableEq V] in
theorem left_pack (z : Space (I ⊕ U)) :
    finish A E₁ F G ((S.L U V).toEuclideanLin z) = S.leftState E₁ F z := by
  let y := (S.L U V).toEuclideanLin z
  have h : second (second y) = 0 := by
    simp [y,L,second,Matrix.toLpLin_apply,Function.comp_def]
    rfl
  change join (join (E₁ (first y)) 0) (join (F (first (second y)))
    (eval A (G (second (second y))))) = _
  rw [h,map_zero,map_zero]
  rfl

omit [DecidableEq U] in
theorem right_pack (z : Space (I ⊕ V)) :
    start A E₀ F G ((S.prep U V).toEuclideanLin z) = S.rightState E₀ G z := by
  let y := (S.prep U V).toEuclideanLin z
  have h : first (second y) = 0 := by
    simp [y,prep,second,first,Matrix.toLpLin_apply,Function.comp_def]
    rfl
  change join (join (E₀ (first y)) 0) (join ((eval A).symm (F (first (second y))))
    (G (second (second y)))) = _
  rw [h,map_zero,map_zero]
  rfl

variable (u : Fin (n+2)) (hs : s ≤ n+2) (ht : t ≤ n+2) (P Q : Circuit (n+2))
    (e : Space (I ⊕ V) ≃ₗᵢ[ℂ] State s) (f : Space (I ⊕ U) ≃ₗᵢ[ℂ] State t)

def word (s t : ℕ) := Source.particle u s t (P ++ appendTag (appendTag A)) Q 1

theorem cost :
    (word A u P Q s t).length ≤
      3*(P.length+A.length+Q.length)+2*(60*(n+2)+91) ∧
    n+2 + Source.scratch (n+2) = 3*(n+2)+3 := by
  simpa [word] using price (s := s) (t := t) u P (appendTag (appendTag A)) Q

theorem bypass {η δ ε : ℝ} (hη : 0 ≤ η) (hδ : 0 ≤ δ) (hε : 0 ≤ ε)
    (hr : ∀ z, dist (eval P (Source.embed hs (e z))) (S.rightState E₀ G z) ≤ η*‖z‖)
    (ha : ∀ y, dist (eval A (E₀ y))
      (E₁ ((S.enlarge spare r).geom.matrix.toEuclideanLin y)) ≤ δ*‖y‖)
    (hl : ∀ z, dist (eval Q (Source.embed ht (f z))) (S.leftState E₁ F z) ≤ ε*‖z‖)
    (x : Space I) :
    dist (eval (word A u P Q s t)
        (Source.extend (n+2) (Source.embed hs (e (validIn V x)))))
      (Source.extend (n+2) (Source.embed ht (f (validIn U (S.geom.matrix.toEuclideanLin x)))))
      ≤ 5*(η+δ+ε)*‖x‖ := by
  refine S.circuit spare r u hs ht P (appendTag (appendTag A)) Q (finish A E₁ F G) e f
    (start A E₀ F G) hη hδ hε ?_ (S.star_error spare r A E₀ E₁ F G hδ ha) ?_ x
  · intro z
    rw [S.right_pack]
    exact hr z
  · intro z
    rw [S.left_pack]
    exact hl z

end Fourier.Fmm.Square
