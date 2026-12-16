import Fourier.CoherentResidue
import Fourier.StarShuffle

/-!
# The physical signed window on ordered words

Start with a stream on the physical word alphabets. Its entry specification
is per ordered pair and contains no sum over permutations. Preparing the
star-last signed source contracts the physical entries into the exterior
transform. No condition is placed on entries in extraneous output sectors.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Matrix Classical

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} {d : Data α β}

/-- Only legal orders of the old letters require distinct physical labels. -/
structure InputAlphabet (d : Data α β) (k : ℕ) (Ι : Type) where
  label : (P : d.In k) → (σ : Perm (Fin k)) → OldLegal (d.cols P) σ → Ι
  unique : ∀ {P P' σ σ' l l'}, label P σ l = label P' σ' l' → P = P' ∧ σ = σ'

/-- Canonical full-word encoding, also valid when the star represents
a separate activation instead of a finite content. -/
def wordInput (d : Data α β) (k : ℕ) : d.InputAlphabet k (Fin k → α) where
  label P σ _ := reorder P.val σ
  unique h := by
    have h' := (reorder_eq_iff _ _ _ _).mp h
    exact ⟨Subtype.ext h'.1, h'.2⟩

variable {Ι Ω : Type} (K : d.InputAlphabet k Ι) (L : d.Alphabet k Ω)

def input : Matrix Ι (d.In k) ℂ :=
  Matrix.of fun ω P => ∑ σ : Perm (Fin k),
    if l : OldLegal (d.cols P) σ then
      if ω = K.label P σ l then (source (d.cols P) σ : ℂ) else 0
    else 0

omit [LinearOrder β] in
theorem input_at (P P' : d.In k) (σ : Perm (Fin k)) (l : OldLegal (d.cols P) σ) :
    input K (K.label P σ l) P' = if P = P' then (source (d.cols P) σ : ℂ) else 0 := by
  rw [input, Matrix.of_apply, Finset.sum_eq_single_of_mem σ (Finset.mem_univ σ)]
  · by_cases h : P = P'
    · subst P'
      simp [l]
    · have hn (l') : K.label P σ l ≠ K.label P' σ l' := fun hh => h (K.unique hh).1
      simp [h, hn]
  · intro τ _ hn
    have he (l') : K.label P σ l ≠ K.label P' τ l' :=
      fun hh => hn (K.unique hh).2.symm
    simp [he]

variable [Fintype Ι]

omit [LinearOrder β] in
theorem mul_input (S : Matrix Ω Ι ℂ) (ω : Ω) (P : d.In k) :
    (S * input K) ω P = ∑ σ : Perm (Fin k),
      if l : OldLegal (d.cols P) σ then
        S ω (K.label P σ l) * (source (d.cols P) σ : ℂ) else 0 := by
  rw [Matrix.mul_apply]
  simp only [input, Matrix.of_apply, Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun σ _ => ?_
  by_cases l : OldLegal (d.cols P) σ
  · simp [l, mul_ite]
  · simp [l]

omit [LinearOrder β] in
theorem input_columns (g : IntegerBoundary d) : (input K)ᴴ * input K = 1 := by
  have spaced (P : d.In k) : StarShuffle.Spaced (d.cols P) :=
    (spacing_of_int (fun _ : Fin k => 0) (d.cols P) (fun _ => ⟨0, by simp⟩)
      (fun j y => g.input (word P.val j) y)).old
  ext P' P
  rw [mul_input]
  by_cases h : P = P'
  · subst P'
    have h₁ := StarShuffle.legal_normalized (d.cols P) (g.columns P) (spaced P)
    rw [Matrix.one_apply_eq, ← Complex.ofReal_one, ← h₁, Complex.ofReal_sum, Finset.sum_filter]
    refine Finset.sum_congr rfl fun σ _ => ?_
    by_cases l : OldLegal (d.cols P) σ <;>
      simp [l, Matrix.conjTranspose_apply, input_at, sq]
  · rw [Matrix.one_apply_ne (Ne.symm h)]
    refine Finset.sum_eq_zero fun σ _ => ?_
    by_cases l : OldLegal (d.cols P) σ <;>
      simp [l, Matrix.conjTranspose_apply, input_at, h]

/-- A physical entry is one product of shifted residues. The two
chronological tests set the entry to zero on disallowed paths. -/
def physicalEntry (u : d.Spectators k) (Q : d.Out k) (τ : Perm (Fin k))
    (P : d.In k) (σ : Perm (Fin k)) : ℂ :=
  if Admissible (d.rows Q ∘ τ) (d.cols P) σ then
    ((∏ i, residueStep (d.rows Q ∘ τ) (d.cols P)
      σ (u.row Q P ∘ τ) (u.col Q P) i : ℝ) : ℂ)
  else 0

/-- The input permutation is erased by matrix multiplication, including
the activation position. -/
theorem ordered_sum (g : IntegerBoundary d) (u : d.Spectators k) (S : Matrix Ω Ι ℂ)
    (words : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) = physicalEntry u Q τ P σ)
    (Q : d.Out k) (τ : Perm (Fin k)) (l : Legal (d.rows Q ∘ τ)) (P : d.In k) :
    (S * input K) (L.label Q τ l) P = (residueSum u Q τ P : ℂ) := by
  rw [mul_input, residueSum, Complex.ofReal_sum, Finset.sum_filter]
  refine Finset.sum_congr rfl fun σ _ => ?_
  by_cases ok : Admissible (d.rows Q ∘ τ) (d.cols P) σ
  · have ho := ok.oldLegal _ _ _ (g.lower_forced Q τ P)
    rw [dif_pos ho, words, physicalEntry, if_pos ok, if_pos ok, Complex.ofReal_mul, mul_comm]
  · by_cases ho : OldLegal (d.cols P) σ <;> simp [ho, words, physicalEntry, ok]

variable [Fintype α] [Fintype β] [Fintype Ω]

/-- End-to-end signed input, ordered physical stream and signed output.
The hypotheses concern individual word pairs and the two ambient
isometries, never the permutation sums or the signed-sector compression. -/
theorem ordered_stream (g : IntegerBoundary d) (u : d.Spectators k) (S : Matrix Ω Ι ℂ)
    (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (words : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) = physicalEntry u Q τ P σ) :
    S * input K = signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
        Subtype.val Subtype.val := by
  apply coherent_residue L g u _ _ hU (ordered_sum K L g u S words)
  rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc Sᴴ, hS,
    Matrix.one_mul, input_columns K g]

end Fourier.SignedWindow.Data
