import Fourier.FmmLaunch

/-!
# Amplifying the Cauchy walk with the physical raw-source projections

Only the valid part is promised as input. The two projections throughout
the walk include all raw labels. No unitarity on the padded zero block
is asserted or needed.
-/

noncomputable section
namespace Fourier.Fmm
open FiniteExterior Amplification ContinuousLinearMap
open scoped Matrix InnerProduct

abbrev Space (X : Type) := EuclideanSpace ℂ X

section
variable {A B C : Type} [Fintype A] [Fintype B] [Fintype C]

omit [Fintype C] in
theorem compose [DecidableEq A] [DecidableEq B] (M : Matrix C B ℂ) (N : Matrix B A ℂ) (x : Space A) :
    M.toEuclideanLin (N.toEuclideanLin x) = (M*N).toEuclideanLin x := by
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Matrix.mulVec_mulVec]

def iso [DecidableEq A] [DecidableEq B] (M : Matrix B A ℂ) (h : Mᴴ * M = 1) : Space A →ₗᵢ[ℂ] Space B :=
  M.toEuclideanLin.isometryOfInner (by
    intro x y
    rw [← LinearMap.adjoint_inner_right,← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
      compose,h]
    simp [Matrix.toEuclideanLin])

theorem project [DecidableEq A] [DecidableEq B] [DecidableEq C] (M : Matrix C B ℂ) (N : Matrix C A ℂ)
    (hm : Mᴴ * M = 1) (hn : Nᴴ * N = 1) (T : Matrix B A ℂ) (z : ℂ)
    (h : Mᴴ * N = z • T) (x : Space A) :
    proj (iso M hm) (iso N hn x) = z • iso M hm (T.toEuclideanLin x) := by
  have e : (((iso M hm).toContinuousLinearMap)†) (iso N hn x) = z • T.toEuclideanLin x := by
    change ((M.toEuclideanLin.toContinuousLinearMap)†) (N.toEuclideanLin x) = _
    rw [← LinearMap.adjoint_toContinuousLinearMap,
      ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint]
    change Mᴴ.toEuclideanLin (N.toEuclideanLin x) = _
    rw [compose,h,map_smul]
    rfl
  exact (congrArg (iso M hm) e).trans (map_smul _ _ _)

def validIn (B : Type) [Fintype B] (x : Space A) : Space (A ⊕ B) :=
  WithLp.toLp 2 (Sum.elim x.ofLp 0)

omit [Fintype B] in
theorem block_valid [DecidableEq A] (M : Matrix B A ℂ) (U V : Type) [Fintype U] [Fintype V] [DecidableEq V] (x : Space A) :
    (Matrix.fromBlocks M (0 : Matrix B V ℂ) (0 : Matrix U A ℂ) 0).toEuclideanLin
      (validIn V x) = validIn U (M.toEuclideanLin x) := by
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,validIn,Matrix.fromBlocks_mulVec,
    Function.comp_def]
end

instance {X Y : Type} [DecidableEq X] [DecidableEq Y] : DecidableEq (Signal X Y) :=
  inferInstanceAs (DecidableEq ((X × Y) ⊕ (X × Y) ⊕ X ⊕ Y))

namespace Geometry
variable {p : Plan} {X Y : Type} (G : Geometry p.d X Y)
  (U V : Type) [DecidableEq X] [DecidableEq Y] [DecidableEq U] [DecidableEq V]
  [Fintype X] [Fintype Y] [Fintype U] [Fintype V]

/-- The amplified vector has positive phase and the entire rejection
and invalid-source sector is clean after undoing the row launch. -/
theorem amplified (orth : G.matrixᴴ * G.matrix = 1) (x : Space Y) :
    walk (iso (G.R U V) (G.R_iso U V orth)) (iso (G.L U V) (G.L_iso U V))
      (validIn V x) p.rounds =
    iso (G.L U V) (G.L_iso U V) (validIn U (G.matrix.toEuclideanLin x)) := by
  apply walk_exact _ _ _ _ (angle p)
  · rw [project _ _ _ _ _ _ (G.cross U V),block_valid]
  · have e := congrArg Matrix.conjTranspose (G.cross U V)
    rw [Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose,
      Matrix.conjTranspose_smul,Complex.star_def,Complex.conj_ofReal,
      Matrix.fromBlocks_conjTranspose] at e
    simp only [Matrix.conjTranspose_zero] at e
    rw [project _ _ _ _ _ _ e,block_valid,compose,orth]
    simp [Matrix.toEuclideanLin]
  · unfold angle
    field_simp
    ring
  · apply ne_of_gt
    apply Real.cos_pos_of_mem_Ioo
    rw [angle_eq]
    have := J_pos p
    exact ⟨lt_trans (neg_lt_zero.mpr (by positivity)) (by positivity),
      div_lt_div_of_pos_left Real.pi_pos (by norm_num) (by linarith)⟩

end Geometry
end Fourier.Fmm
