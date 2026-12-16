import Fourier.GridSweep
import Mathlib.Data.Matrix.Block

/-!
# A whole singleton sweep as a direct sum

The input permutation moves the right tableau next to the predecessor
shape. The output permutation appends the new box to exactly this tableau.
Between them the tag and left tableau undergo a single dependent block
diagonal matrix. The statements concern the full spaces, including
superpositions of different shapes and different spectator tableaux.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Grid
open Contents

abbrev SweepSector (n : ℕ) := Σ μ : Shape n, Tableau μ
abbrev SweepSource (n : ℕ) := Σ s : SweepSector n, OneBox.Source s.1
abbrev SweepTarget (n : ℕ) := Σ s : SweepSector n, OneBox.Destination s.1

/-- Convert the block register to the external tag and label registers. -/
def sweepIn (n : ℕ) : SweepSource n ≃ Fin (n+1) × Label n where
  toFun := fun ⟨⟨μ,T⟩,i,P⟩ => (i,⟨μ,P,T⟩)
  invFun := fun ⟨i,μ,P,T⟩ => ⟨⟨μ,T⟩,i,P⟩
  left_inv := by rintro ⟨⟨_,_⟩,_,_⟩; rfl
  right_inv := by rintro ⟨_,_,_,_⟩; rfl

/-- The output right tableau recovers the entire sector, including
the predecessor, by splitting its last step. -/
def sweepOut (n : ℕ) : SweepTarget n ≃ Label (n+1) :=
  Equiv.trans (show SweepTarget n ≃
    (Σ ν : Shape (n+1), Tableau ν × (Σ d : Down ν, Tableau d.val)) from
    { toFun := fun ⟨⟨μ,T⟩,⟨ν,h⟩,Q⟩ => ⟨ν,Q,⟨μ,h⟩,T⟩
      invFun := fun ⟨ν,Q,⟨μ,h⟩,T⟩ => ⟨⟨μ,T⟩,⟨ν,h⟩,Q⟩
      left_inv := by rintro ⟨⟨_,_⟩,⟨_,_⟩,_⟩; rfl
      right_inv := by rintro ⟨_,_,⟨_,_⟩,_⟩; rfl })
    (Equiv.sigmaCongrRight fun ν => Equiv.prodCongr (Equiv.refl _) (splitTableau ν))

variable {n : ℕ}

theorem sweepOut_apply {μ : Shape n} {ν : Shape (n+1)} (h : μ.val ≤ ν.val)
    (T : Tableau μ) (Q : Tableau ν) :
    sweepOut n ⟨⟨μ,T⟩,⟨ν,h⟩,Q⟩ = ⟨ν,Q,addLast h T⟩ := rfl

/-- A usable substitution point for a family of factorizations indexed
only by the predecessor shape, with the spectator retained coherently. -/
def assembleSweep (D : ∀ μ : Shape n, Matrix (OneBox.Destination μ) (OneBox.Source μ) ℂ) :
    Matrix (Label (n+1)) (Fin (n+1) × Label n) ℂ :=
  Matrix.reindex (sweepOut n) (sweepIn n)
    (Matrix.blockDiagonal' (fun s : SweepSector n => D s.1))

def sweepMatrix (n : ℕ) : Matrix (Label (n+1)) (Fin (n+1) × Label n) ℂ :=
  assembleSweep OneBox.matrix

/-- Evaluation on an arbitrary vector leaves only the chosen block.
Orthogonal sectors may have different dimensions. -/
theorem block_mulVec {S : Type*} [Fintype S] [DecidableEq S]
    {A B : S → Type*} [∀ s, Fintype (A s)] (D : ∀ s, Matrix (B s) (A s) ℂ)
    (v : (Σ s, A s) → ℂ) (s : S) (j : B s) :
    (Matrix.blockDiagonal' D *ᵥ v) ⟨s,j⟩ = (D s *ᵥ (fun i => v ⟨s,i⟩)) j := by
  simp only [Matrix.mulVec, dotProduct]
  rw [Fintype.sum_sigma, Fintype.sum_eq_single s]
  · simp only [Matrix.blockDiagonal'_apply_eq]
  · intro t ht
    exact Finset.sum_eq_zero fun i _ => by
      rw [Matrix.blockDiagonal'_apply_ne D j i (Ne.symm ht), zero_mul]

theorem assembleSweep_apply
    (D : ∀ μ : Shape n, Matrix (OneBox.Destination μ) (OneBox.Source μ) ℂ)
    (v : Fin (n+1) × Label n → ℂ) (s : SweepSector n) (a : OneBox.Destination s.1) :
    (assembleSweep D *ᵥ v) (sweepOut n ⟨s,a⟩) =
      (D s.1 *ᵥ (fun u => v (sweepIn n ⟨s,u⟩))) a := by
  rw [assembleSweep, Matrix.reindex_apply, Matrix.submatrix_mulVec_equiv,
    Function.comp_apply, Equiv.symm_apply_apply, Equiv.symm_symm, block_mulVec]
  rfl

/-- Equality on the entire input space, with no support hypothesis. -/
theorem sweepMatrix_induction (y : Fin (n+1) → Label n → ℂ) :
    sweepMatrix n *ᵥ Function.uncurry y = inductionStep n y := by
  funext z
  obtain ⟨⟨⟨μ,T⟩,⟨ν,h⟩,Q⟩,rfl⟩ := (sweepOut n).surjective z
  rw [sweepMatrix, assembleSweep_apply, sweepOut_apply, induction_step_apply]
  rw [Matrix.mulVec, dotProduct, Fintype.sum_prod_type]
  rfl

theorem sweepMatrix_mulVec (y : Fin (n+1) → Label n → ℂ) :
    sweepMatrix n *ᵥ Function.uncurry y = sweep n y :=
  (sweepMatrix_induction y).trans (sweep_eq y).symm

theorem assembleSweep_eq
    {D : ∀ μ : Shape n, Matrix (OneBox.Destination μ) (OneBox.Source μ) ℂ}
    (h : ∀ μ, D μ = OneBox.matrix μ) : assembleSweep D = sweepMatrix n := by
  rw [funext h]
  rfl

/-- The input and output changes of basis are permutations. Hence both
matrix identities lift directly from the individual induction blocks. -/
theorem sweepMatrix_columns (n : ℕ) : (sweepMatrix n)ᴴ * sweepMatrix n = 1 := by
  rw [sweepMatrix, assembleSweep, Matrix.reindex_apply, Matrix.conjTranspose_submatrix,
    Matrix.submatrix_mul_equiv, Matrix.blockDiagonal'_conjTranspose,
    ← Matrix.blockDiagonal'_mul]
  simp_rw [OneBox.columns]
  rw [show (fun s : SweepSector n => (1 : Matrix (OneBox.Source s.1) (OneBox.Source s.1) ℂ)) =
    (1 : ∀ s : SweepSector n, Matrix (OneBox.Source s.1) (OneBox.Source s.1) ℂ) from rfl,
    Matrix.blockDiagonal'_one, Matrix.submatrix_one_equiv]

theorem sweepMatrix_rows (n : ℕ) : sweepMatrix n * (sweepMatrix n)ᴴ = 1 := by
  rw [sweepMatrix, assembleSweep, Matrix.reindex_apply, Matrix.conjTranspose_submatrix,
    Matrix.submatrix_mul_equiv, Matrix.blockDiagonal'_conjTranspose,
    ← Matrix.blockDiagonal'_mul]
  simp_rw [OneBox.rows]
  rw [show (fun s : SweepSector n =>
      (1 : Matrix (OneBox.Destination s.1) (OneBox.Destination s.1) ℂ)) =
    (1 : ∀ s : SweepSector n, Matrix (OneBox.Destination s.1) (OneBox.Destination s.1) ℂ)
      from rfl, Matrix.blockDiagonal'_one, Matrix.submatrix_one_equiv]

/-- Assemble two successive factors without forgetting the coherent sector
between them. The intermediate dimension may depend on the shape. -/
theorem sweepMatrix_factor {M : Shape n → Type} [∀ μ, Fintype (M μ)]
    (L : ∀ μ, Matrix (OneBox.Destination μ) (M μ) ℂ)
    (R : ∀ μ, Matrix (M μ) (OneBox.Source μ) ℂ)
    (h : ∀ μ, L μ * R μ = OneBox.matrix μ) :
    sweepMatrix n =
      (Matrix.blockDiagonal' (fun s : SweepSector n => L s.1)).submatrix
        (sweepOut n).symm id *
      (Matrix.blockDiagonal' (fun s : SweepSector n => R s.1)).submatrix
        id (sweepIn n).symm := by
  rw [← assembleSweep_eq (D := fun μ => L μ * R μ) h, assembleSweep, Matrix.reindex_apply]
  have eq := Matrix.submatrix_mul_equiv
    (Matrix.blockDiagonal' (fun s : SweepSector n => L s.1))
    (Matrix.blockDiagonal' (fun s : SweepSector n => R s.1))
    (sweepOut n).symm (Equiv.refl _) (sweepIn n).symm
  rw [← Matrix.blockDiagonal'_mul] at eq
  exact eq.symm

/-- The literal reversed block network evaluates the inverse induction
on every output, with no projection onto selected sectors. -/
theorem sweepMatrix_adjoint (z : Label (n+1) → ℂ) :
    (sweepMatrix n)ᴴ *ᵥ z = Function.uncurry ((inductionStep n).symm z) := by
  obtain ⟨y, rfl⟩ := (inductionStep n).surjective z
  rw [LinearEquiv.symm_apply_apply, ← sweepMatrix_induction, Matrix.mulVec_mulVec,
    sweepMatrix_columns, Matrix.one_mulVec]

/-- The column description obtained by feeding one basis vector through
the crossing recurrence is exactly the reindexed block matrix. -/
theorem sweepMatrix_entry (z : Label (n+1)) (u : Fin (n+1) × Label n) :
    sweepMatrix n z u = sweep n (Function.curry (Pi.single u 1)) z := by
  rw [← sweepMatrix_mulVec, Function.uncurry_curry, Matrix.mulVec_single_one]
  rfl

end Fourier.Young.Grid
