import Fourier.WindowUnitary

/-!
# Clean coherent approximation on the signed sector

The wedge implementation runs on all subsets, including labels outside
the forced sector. Initialize the forced labels isometrically. Only the
ideal answer is confined to that sector. Compare the entire output,
including scratch and any leaked amplitude, with this embedded answer.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.SignedWindow.Data
open Exterior

variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
  (d : Data α β) {k : ℕ}

private def put {ι : Type} [DecidableEq ι] (p : ι → Prop) : Matrix ι (Subtype p) ℂ :=
  Matrix.of fun i a => if i = a.val then 1 else 0

private theorem put_columns {ι : Type} [Fintype ι] [DecidableEq ι] (p : ι → Prop) :
    (put p)ᴴ * put p = 1 := by
  ext a b
  simp [Matrix.mul_apply, put, Matrix.one_apply, Matrix.conjTranspose_apply, mul_ite,
    Subtype.ext_iff, eq_comm]

def embedIn (k : ℕ) : Matrix (Basis α k) (d.In k) ℂ :=
  put (fun P : Basis α k => ∀ a, d.forceIn a → a ∈ P.val)

def embedOut (k : ℕ) : Matrix (Basis β k) (d.Out k) ℂ :=
  put (fun Q : Basis β k => ∀ b, d.forceOut b → b ∈ Q.val)

theorem preserve_forced (g : d.IntegerBoundary) (k : ℕ) :
    compound k d.particle * d.embedIn k = d.embedOut k * d.block k := by
  ext Q P
  rw [Matrix.mul_apply, Matrix.mul_apply]
  simp only [embedIn, embedOut, put, Matrix.of_apply, mul_ite, mul_one, mul_zero,
    ite_mul, one_mul, zero_mul, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  by_cases hm : Q ∈ Set.range (Subtype.val : d.Out k → Basis β k)
  · obtain ⟨T,rfl⟩ := hm
    simp [Subtype.val_inj, block]
  · rw [d.missing_row g.injective Q P hm]
    exact (Finset.sum_eq_zero fun T _ => if_neg fun e => hm ⟨T,e.symm⟩).symm

namespace Interlaced
variable {d} (u : d.Interlaced) {γ δ : Type} [Fintype γ] [Fintype δ]
    [LinearOrder γ] [LinearOrder δ]

include u in
theorem clean_error {E : Type} [MetricSpace E]
    {A : Matrix γ α ℂ} {B : Matrix δ β ℂ} {G : Matrix δ γ ℂ}
    (hA : Aᴴ * A = 1) (hB : Bᴴ * B = 1) (hG : Gᴴ * G = 1)
    (prepareIn : Space (Basis α k) → Space (Fin k → γ))
    (prepareOut : E ≃ᵢ Space (Fin k → δ)) (target : Space (Basis β k) → E)
    {η εin εout : ℝ} (hη : 0 ≤ η)
    (he : ∀ y : Space α,
      ‖G.toEuclideanLin (A.toEuclideanLin y) -
        B.toEuclideanLin (d.normalized.particle.toEuclideanLin y)‖ ≤ η * ‖y‖)
    (hi : ∀ x, dist (prepareIn x) ((tensor k A * wedge α k).toEuclideanLin x) ≤
      εin * ‖x‖)
    (ho : ∀ y, dist (prepareOut (target y)) ((tensor k B * wedge β k).toEuclideanLin y) ≤
      εout * ‖y‖)
    (x : Space (d.normalized.In k)) :
    dist (prepareOut.symm ((tensor k G).toEuclideanLin
        (prepareIn ((d.normalized.embedIn k).toEuclideanLin x))))
      (target ((d.normalized.embedOut k).toEuclideanLin
        ((d.normalized.block k).toEuclideanLin x))) ≤ (εin + (k : ℝ) * η + εout) * ‖x‖ := by
  have r := implementation_error k u.one_particle.1 hA hB hG prepareIn prepareOut target
    hη he hi ho ((d.normalized.embedIn k).toEuclideanLin x)
  have hp : (d.normalized.embedIn k)ᴴ * d.normalized.embedIn k = 1 := put_columns _
  rw [norm_of_columns hp, ← apply_mul, d.normalized.preserve_forced u.normalizedBoundary.boundary,
    apply_mul] at r
  exact r

end Interlaced
end Fourier.SignedWindow.Data
