import Fourier.FilteredStep

/-!
# The exterior minor of the geometric Pieri sweep

Here the left hand side is a sum over old orders of products of the
filtered shape-dependent crossings. The right hand side is one minor
of the original boundary table, times the signed output amplitude.
All words, including those placing a star, use the same register.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Boundary.Nodes.Window
open SignedWindow SignedWindow.Data Equiv Exterior Triangular

variable {n h : ℕ} {b : Nodes n}
  (Q : b.table.normalized.Out h) (τ : Perm (Fin h)) (P : b.table.normalized.In h)

private theorem output_at {α β Ω : Type} [LinearOrder α] [LinearOrder β]
    [Fintype β] {d : Data α β} (L : d.Alphabet h Ω) (z : d.Out h → ℂ)
    (A : d.Out h) (ρ : Perm (Fin h)) (l : Legal (d.rows A ∘ ρ)) :
    (∑ B, signed L (L.label A ρ l) B * z B) = (V (d.rows A) ρ : ℂ) * z A := by
  rw [Fintype.sum_eq_single A]
  · rw [signed_at L A A ρ l, if_pos rfl]
  · intro T he
    rw [signed_at L A T ρ l, if_neg (Ne.symm he), zero_mul]

/-- Entrywise identity before contraction against the output strip.
The determinant uses every forced coordinate in its original order. -/
theorem pieri_minor (pad : Padded b) (l : Legal (b.table.normalized.rows Q ∘ τ)) :
    (∑ σ : Perm (Fin h), if OldLegal (b.table.normalized.cols P) σ then
      pieriProduct Q τ P σ * (source (b.table.normalized.cols P) σ : ℂ) else 0) =
      (V (b.table.normalized.rows Q) τ : ℂ) *
        (b.table.normalized.particle.submatrix (word Q.val) (word P.val)).det := by
  let L := b.table.normalized.wordAlphabet h
  have eh := congrArg (fun M => M (L.label Q τ l) P) (horizontal_stream b.interlaced h)
  dsimp only at eh
  rw [mul_input, Matrix.mul_apply] at eh
  have out := output_at L (fun B => b.table.normalized.block h B P) Q τ l
  refine Eq.trans ?_ (eh.trans out)
  refine Finset.sum_congr rfl fun σ _ => ?_
  by_cases m : OldLegal (b.table.normalized.cols P) σ
  · rw [if_pos m, dif_pos m, ← pieri_product Q τ P σ pad l m]
    rfl
  · simp [m]

/-- Any isometry on another encoding that uses exactly the geometric
Pieri rule agrees with the derived stream on the entire input subspace.
The embedding can include arbitrary additional word types and workspace. -/
theorem transport {Ι Ω : Type} [Fintype Ι] [Fintype Ω]
    (K : b.table.normalized.InputAlphabet h Ι) (L : b.table.normalized.Alphabet h Ω)
    (pad : Padded b) (S : Matrix Ω Ι ℂ) (hs : Sᴴ * S = 1)
    (rule : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) = pieriProduct Q τ P σ) :
    S * Data.input K = signed L * b.table.normalized.block h := by
  apply b.interlaced.horizontal _ _ S hs
  intro Q τ l P σ m
  rw [rule, ← pieri_product Q τ P σ pad l m]
  exact stream_entry b.interlaced Q τ P σ l m

/-- The vertical stream uses changes in the two local counts on the
same word registers. Its endpoint signs include the activation phase. -/
theorem vertical_product (v : b.table.normalized.Physical) (σ : Perm (Fin h))
    (pad : Padded b) (l : Legal (b.table.normalized.rows Q ∘ τ))
    (m : OldLegal (b.table.normalized.cols P) σ) :
    Physical.verticalSweep v h (reorder Q.val τ) (reorder P.val σ) =
      ((v.pathSign Q τ P σ : ℤ) : ℂ) * pieriProduct Q τ P σ := by
  rw [Physical.verticalSweep, v.network_decorate, ← pieri_product Q τ P σ pad l m]
  rfl

end Fourier.Boundary.Nodes.Window
