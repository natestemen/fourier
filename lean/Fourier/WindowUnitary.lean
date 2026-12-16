import Fourier.InterlacedWindow
import Fourier.Particle
import Fourier.VerticalStream

/-!
# Signed window on interlacing coordinates

Integer interlacing after blocked-pair deletion determines both
normalizations and gives unitarity on the actual forced sector. A
separate theorem compares an ordered-word implementation with this
matrix on the signed input, using only the ordered entry tests and
isometry of the implementation.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data.Interlaced
open Exterior

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  {d : Data α β} (u : d.Interlaced) {k : ℕ}

include u in
theorem one_particle :
    d.normalized.particleᴴ * d.normalized.particle = 1 ∧
    d.normalized.particle * d.normalized.particleᴴ = 1 := by
  let g := u.normalizedBoundary.boundary
  let f := u.normalizedBoundary.residues (fun _ _ => rfl) (fun _ _ => rfl)
  exact ⟨d.normalized.particle_columns g f, d.normalized.particle_rows g f⟩

include u in
theorem unitary (k : ℕ) :
    (d.normalized.block k)ᴴ * d.normalized.block k = 1 ∧
    d.normalized.block k * (d.normalized.block k)ᴴ = 1 :=
  ⟨d.normalized.block_columns k u.normalizedBoundary.boundary.injective u.one_particle.1,
    d.normalized.block_rows k u.inputDistinct u.one_particle.2⟩

variable {Ι Ω : Type} [Fintype Ι] [Fintype Ω]
  (K : d.normalized.InputAlphabet k Ι) (L : d.normalized.Alphabet k Ω)

omit [Fintype Ω] in
theorem normalized_stream : residueStream L (u.spectators k) = signed L * d.normalized.block k := by
  rw [u.normalized_coherent L, sandwich]
  rfl

theorem stream_isometric :
    (residueStream L (u.spectators k))ᴴ * residueStream L (u.spectators k) = 1 := by
  rw [u.normalized_stream L, Matrix.conjTranspose_mul, Matrix.mul_assoc,
    ← Matrix.mul_assoc (signed L)ᴴ, signed_columns L u.normalizedBoundary.boundary.separated,
    Matrix.one_mul, (u.unitary k).1]

theorem horizontal (S : Matrix Ω Ι ℂ) (isom : Sᴴ * S = 1)
    (words : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) =
      physicalEntry (u.spectators k) Q τ P σ) :
    S * Data.input K = signed L * d.normalized.block k := by
  rw [← u.normalized_stream L, u.normalized_coherent L]
  exact ordered_stream K L u.normalizedBoundary.boundary _ S isom u.one_particle.1 words

theorem vertical (v : d.normalized.Physical) (S : Matrix Ω Ι ℂ) (isom : Sᴴ * S = 1)
    (words : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) =
      ((v.pathSign Q τ P σ : ℤ) : ℂ) * physicalEntry (u.spectators k) Q τ P σ) :
    S * v.symmetricIn K = v.symmetricOut L * v.verticalBlock k :=
  v.vertical_stream K L u.normalizedBoundary.boundary _ S isom u.one_particle.1 words

end Fourier.SignedWindow.Data.Interlaced
