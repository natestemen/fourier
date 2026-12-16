import Fourier.FreeResidue
import Fourier.Cauchy
import Mathlib.Data.Matrix.Block

/-!
# Unitarity on the full alphabet, including all paired wires

Use the same row and column partitions as in the residue products. In
these coordinates the one-particle matrix is an identity block plus a
strict Cauchy block. Undo both permutations without changing the order
in which any subsequent minor is taken.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open Triangular

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  (d : Data α β) (g : d.DistinctNodes) (f : d.FreeWeights)

def strictPart : Matrix d.X (Option d.Y) ℂ :=
  Cauchy.matrix d.nodeX d.nodeY (fun i => d.row i.val) (fun j => d.col j.val)

theorem particle_blocks :
    d.particle.submatrix (d.splitRows g) (d.splitCols g f) =
      Matrix.fromBlocks (1 : Matrix d.Forced d.Forced ℂ) 0 0 d.strictPart := by
  ext (w | i) (z | j)
  · change d.particle (d.wire w) z.val = (1 : Matrix d.Forced d.Forced ℂ) w z
    have iff : d.p z.val = some (d.q (d.wire w)) ↔ w = z := by
      rw [← d.wire_eq, g.inputDistinct.eq_iff, Subtype.val_inj, eq_comm]
    have fw : d.forceOut (d.wire w) := ⟨_,d.wire_eq w⟩
    rw [particle, Matrix.of_apply, Matrix.one_apply]
    split
    · rename_i h
      simp [iff.mp h]
    · rename_i h
      simp [fw, mt iff.mpr h]
  · change d.particle (d.wire w) (d.freeCol f j) = 0
    have ne : d.p (d.freeCol f j) ≠ some (d.q (d.wire w)) :=
      fun he => d.free_not_forced f j ⟨_,he⟩
    have fw : d.forceOut (d.wire w) := ⟨_,d.wire_eq w⟩
    simp [particle, ne, fw]
  · change d.particle i.val z.val = 0
    have ne : d.p z.val ≠ some (d.q i.val) := fun he => i.property ⟨_,he⟩
    simp [particle, ne, z.property]
  · change d.particle i.val (d.freeCol f j) = d.strictPart i j
    have ne : d.p (d.freeCol f j) ≠ some (d.q i.val) := fun he => i.property ⟨_,he⟩
    rw [particle, Matrix.of_apply, if_neg ne, if_neg (not_or.mpr ⟨i.property,d.free_not_forced f j⟩)]
    cases j with
    | none => simp [freeCol, f.isStar, d.unit_star f, bare, strictPart, Cauchy.matrix]
    | some j =>
      simp [freeCol, d.y_eq, bare, strictPart, Cauchy.matrix, nodeX, div_eq_mul_inv, mul_assoc]

include g f in
theorem particle_columns_free : d.particleᴴ * d.particle = 1 := by
  have hs : d.strictPartᴴ * d.strictPart = 1 :=
    (Cauchy.orthogonal _ _ _ _ (d.x_inj g) (d.y_inj g) d.xy
      (d.free_card g f) (d.row_residue g f) (d.col_residue g f)).1
  let R := d.splitRows g
  let C := d.splitCols g f
  have e : (d.particle.submatrix R C)ᴴ * d.particle.submatrix R C = 1 := by
    rw [show d.particle.submatrix R C = _ from d.particle_blocks g f,
      Matrix.fromBlocks_conjTranspose, Matrix.fromBlocks_multiply]
    simp [hs, Matrix.fromBlocks_one]
  change (d.particleᴴ.submatrix C R) * (d.particle.submatrix R C) = 1 at e
  rw [Matrix.submatrix_mul_equiv] at e
  ext a b
  obtain ⟨a,rfl⟩ := C.surjective a
  obtain ⟨b,rfl⟩ := C.surjective b
  simpa only [Matrix.submatrix_apply, Matrix.one_apply, C.injective.eq_iff] using
    congrArg (fun M => M a b) e

include g f in
theorem particle_rows_free : d.particle * d.particleᴴ = 1 :=
  (Matrix.mul_eq_one_comm_of_card_eq _ _ ℂ f.card).mp (d.particle_columns_free g f)

def FullResidues.free {d : Data α β} (r : d.FullResidues) : d.FreeWeights :=
  ⟨r.card, r.star, r.isStar, fun b _ => r.rowPos b, fun a _ => r.colPos a, r.row, r.col⟩

theorem particle_columns (h : d.IntegerBoundary) (r : d.FullResidues) :
    d.particleᴴ * d.particle = 1 :=
  d.particle_columns_free ⟨h.injective, h.inputDistinct⟩ r.free

theorem particle_rows (h : d.IntegerBoundary) (r : d.FullResidues) :
    d.particle * d.particleᴴ = 1 :=
  d.particle_rows_free ⟨h.injective, h.inputDistinct⟩ r.free

end Fourier.SignedWindow.Data
