import Fourier.WindowStream
import Fourier.VerticalPhase

/-!
# Vertical insertion on symmetric window words

A diagonal change of signs on the two full physical alphabets converts
the vertical stream to the horizontal stream on transposed contents. The
input and output vectors have nonnegative entries. The remaining signs
depend only on the two endpoints, so they multiply the exterior matrix by
two diagonal unitaries.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular VerticalPhase
open scoped Matrix Classical

section Signs

variable {I J K : Type} [DecidableEq I] [DecidableEq J] [DecidableEq K]

private def scalar (u : ℤˣ) : ℂ := ((u : ℤ) : ℂ)

private theorem scalar_mul (u v : ℤˣ) : scalar (u * v) = scalar u * scalar v := by
  simp [scalar]

private theorem scalar_sq (u : ℤˣ) : scalar u * scalar u = 1 := by
  rw [← scalar_mul, ← sq, Int.units_sq]
  simp [scalar]

private def diag (s : I → ℤˣ) : Matrix I I ℂ := Matrix.diagonal (scalar ∘ s)

private theorem diag_sq [Fintype I] (s : I → ℤˣ) : diag s * diag s = 1 := by
  ext i j
  by_cases h : i = j
  · subst j
    simp [diag, scalar_sq]
  · simp [diag, h]

private theorem diag_adjoint (s : I → ℤˣ) : (diag s)ᴴ = diag s := by
  ext i j
  by_cases h : i = j
  · subst j
    simp [diag, scalar]
  · simp [diag, h, Ne.symm h, Matrix.conjTranspose_apply]

variable [Fintype I] [Fintype J] [Fintype K]

private def twist (r : J → ℤˣ) (s : I → ℤˣ) (A : Matrix J I ℂ) : Matrix J I ℂ :=
  diag r * A * diag s

private theorem twist_apply (r : J → ℤˣ) (s : I → ℤˣ) (A : Matrix J I ℂ) (j : J) (i : I) :
    twist r s A j i = scalar (r j) * A j i * scalar (s i) := by
  simp [twist, diag]

private theorem twist_twice (r : J → ℤˣ) (s : I → ℤˣ) (A : Matrix J I ℂ) :
    twist r s (twist r s A) = A := by
  unfold twist
  rw [← Matrix.mul_assoc, ← Matrix.mul_assoc,
    diag_sq, Matrix.one_mul, Matrix.mul_assoc, diag_sq, Matrix.mul_one]

private theorem twist_mul (r : K → ℤˣ) (s : J → ℤˣ) (t : I → ℤˣ)
    (A : Matrix K J ℂ) (B : Matrix J I ℂ) :
    twist r s A * twist s t B = twist r t (A * B) := by
  unfold twist
  simp only [Matrix.mul_assoc]
  rw [← Matrix.mul_assoc (diag s), diag_sq, Matrix.one_mul]

private theorem twist_columns (r : J → ℤˣ) (s : I → ℤˣ) {A : Matrix J I ℂ} (h : Aᴴ * A = 1) :
    (twist r s A)ᴴ * twist r s A = 1 := by
  have ha : (twist r s A)ᴴ = twist s r Aᴴ := by
    simp only [twist, Matrix.conjTranspose_mul, diag_adjoint, Matrix.mul_assoc]
  rw [ha, twist_mul, h, twist, Matrix.mul_one, diag_sq]

end Signs


variable {α β Ι Ω : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} {d : Data α β}

/-- The actual, untransposed contents. The given matrix data use their
negatives in increasing order. -/
structure Physical (d : Data α β) where
  B : Counts
  q : β → ℤ
  p : α → Option ℤ
  rows : ∀ b, d.q b = -(q b : ℝ)
  cols : ∀ a, d.p a = (p a).map fun y => -(y : ℝ)
  orderQ : StrictAnti q
  orderP : ∀ a b, a < b ↔ p b < p a

namespace Physical

variable (v : d.Physical)

def qWord (Q : d.Out k) := v.q ∘ word Q.val
def pWord (P : d.In k) := v.p ∘ word P.val

theorem transposed_rows (Q : d.Out k) : d.rows Q = transposed (v.qWord Q) := by
  funext i
  exact v.rows _

theorem transposed_cols (P : d.In k) : d.cols P = transposedIn (v.pWord P) := by
  funext i
  exact v.cols _

def rowSign (Q : d.Out k) : ℤˣ := sign (∑ i, v.B.gt (v.qWord Q i))

def colSign (P : d.In k) : ℤˣ :=
  let p := v.pWord P
  sign ((1 + (count p : ℤ)) * ((k : ℤ) - count p) + ∑ i, (p i).elim 0 v.B.ge)

theorem endpoint (Q : d.Out k) (P : d.In k) :
    v.rowSign Q * v.colSign P = sign (exponent v.B (v.qWord Q) (v.pWord P)) := by
  have ha (a b : ℤ) : sign a * sign b = sign (a + b) := (zpow_add _ _ _).symm
  simp only [rowSign, colSign, exponent, boundary, ha, Finset.sum_add_distrib]
  congr 1
  ring

/-- Ratio of the vertical and transposed-horizontal path entries. -/
def pathSign (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k)) : ℤˣ :=
  ∏ j, sign (step v.B (v.qWord Q ∘ τ) (v.pWord P ∘ σ) j)

theorem pathSign_eq (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k)) :
    v.pathSign Q τ P σ = (τ.sign * v.rowSign Q) * (σ.sign * v.colSign P) := by
  have hq : StrictAnti (v.qWord Q) :=
    v.orderQ.comp_strictMono (Q.val.val.orderEmbOfFin Q.val.property).strictMono
  have hp : StarLast (v.pWord P) := fun i j =>
    ((P.val.val.orderEmbOfFin P.val.property).lt_iff_lt.symm).trans (v.orderP _ _)
  have hh : v.pathSign Q τ P σ * τ.sign * σ.sign = v.rowSign Q * v.colSign P := by
    rw [v.endpoint]
    exact sorted_phase v.B hq hp τ σ
  calc
    _ = (v.pathSign Q τ P σ * τ.sign * σ.sign) * (τ.sign * σ.sign) := by
      rw [mul_assoc (v.pathSign Q τ P σ), mul_assoc, ← sq, Int.units_sq, mul_one]
    _ = _ := by rw [hh]; ac_rfl

private def liftIn (K : d.InputAlphabet k Ι) (x : Ι) : ℤˣ :=
  if h : ∃ P σ l, x = K.label P σ l then
    h.choose_spec.choose.sign * v.colSign h.choose else 1

private def liftOut (L : d.Alphabet k Ω) (x : Ω) : ℤˣ :=
  if h : ∃ Q τ l, x = L.label Q τ l then
    h.choose_spec.choose.sign * v.rowSign h.choose else 1

private theorem liftIn_at (K : d.InputAlphabet k Ι) (P : d.In k) (σ : Perm (Fin k))
    (l : OldLegal (d.cols P) σ) :
    v.liftIn K (K.label P σ l) = σ.sign * v.colSign P := by
  have h : ∃ P' σ' l', K.label P σ l = K.label P' σ' l' := ⟨P, σ, l, rfl⟩
  have he := K.unique h.choose_spec.choose_spec.choose_spec
  rw [liftIn, dif_pos h, ← he.2, ← he.1]

private theorem liftOut_at (L : d.Alphabet k Ω) (Q : d.Out k) (τ : Perm (Fin k))
    (l : Legal (d.rows Q ∘ τ)) :
    v.liftOut L (L.label Q τ l) = τ.sign * v.rowSign Q := by
  have h : ∃ Q' τ' l', L.label Q τ l = L.label Q' τ' l' := ⟨Q, τ, l, rfl⟩
  have he := L.unique h.choose_spec.choose_spec.choose_spec
  rw [liftOut, dif_pos h, ← he.2, ← he.1]


variable [Fintype α] [Fintype β] [Fintype Ι] [Fintype Ω]

/-- The positive source coefficients, including uniform star positions. -/
def symmetricIn (K : d.InputAlphabet k Ι) : Matrix Ι (d.In k) ℂ :=
  twist (v.liftIn K) v.colSign (input K)

/-- The positive output coefficients. -/
def symmetricOut (L : d.Alphabet k Ω) : Matrix Ω (d.Out k) ℂ :=
  twist (v.liftOut L) v.rowSign (signed L)

/-- Endpoint signs applied to rows and columns of the same exterior power. -/
def verticalBlock (k : ℕ) : Matrix (d.Out k) (d.In k) ℂ :=
  twist v.rowSign v.colSign (d.block k)

private theorem cancel_sign (a b : ℤˣ) (z : ℂ) :
    scalar (a * b) * (scalar a * z) * scalar b = z := by
  rw [scalar_mul]
  calc
    _ = (scalar a * scalar a) * (scalar b * scalar b) * z := by ring
    _ = _ := by rw [scalar_sq, scalar_sq, one_mul, one_mul]

omit [Fintype β] in
theorem symmetricIn_at (K : d.InputAlphabet k Ι) (P : d.In k) (σ : Perm (Fin k))
    (l : OldLegal (d.cols P) σ) :
    v.symmetricIn K (K.label P σ l) P =
      ((oldRoot (d.cols P) σ / Real.sqrt (k.factorial : ℝ) : ℝ) : ℂ) := by
  rw [symmetricIn, twist_apply, liftIn_at, input_at, if_pos rfl, source,
    Complex.ofReal_mul, Complex.ofReal_intCast]
  exact cancel_sign _ _ _

omit [Fintype α] in
theorem symmetricOut_at (L : d.Alphabet k Ω) (Q : d.Out k) (τ : Perm (Fin k))
    (l : Legal (d.rows Q ∘ τ)) :
    v.symmetricOut L (L.label Q τ l) Q =
      ((root (d.rows Q ∘ τ) / Real.sqrt (k.factorial : ℝ) : ℝ) : ℂ) := by
  rw [symmetricOut, twist_apply, liftOut_at, signed_at, if_pos rfl, V,
    Complex.ofReal_mul, Complex.ofReal_intCast]
  exact cancel_sign _ _ _

theorem verticalBlock_apply (Q : d.Out k) (P : d.In k) :
    v.verticalBlock k Q P =
      ((sign (exponent v.B (v.qWord Q) (v.pWord P)) : ℤ) : ℂ) * d.block k Q P := by
  rw [verticalBlock, twist_apply, ← endpoint]
  change _ = scalar _ * _
  rw [scalar_mul]
  ring

theorem verticalBlock_columns (k : ℕ) (g : IntegerBoundary d)
    (hU : d.particleᴴ * d.particle = 1) : (v.verticalBlock k)ᴴ * v.verticalBlock k = 1 :=
  twist_columns _ _ (d.block_columns k g.injective hU)

omit [Fintype β] in
theorem symmetricIn_columns (K : d.InputAlphabet k Ι) (g : IntegerBoundary d) :
    (v.symmetricIn K)ᴴ * v.symmetricIn K = 1 := twist_columns _ _ (input_columns K g)

omit [Fintype α] in
theorem symmetricOut_columns (L : d.Alphabet k Ω) (g : IntegerBoundary d) :
    (v.symmetricOut L)ᴴ * v.symmetricOut L = 1 := twist_columns _ _ (signed_columns L g.separated)

theorem verticalBlock_rows (k : ℕ) (g : IntegerBoundary d)
    (hU : d.particle * d.particleᴴ = 1) : v.verticalBlock k * (v.verticalBlock k)ᴴ = 1 := by
  have ha : (v.verticalBlock k)ᴴ = twist v.colSign v.rowSign (d.block k)ᴴ := by
    simp only [verticalBlock, twist, Matrix.conjTranspose_mul, diag_adjoint, Matrix.mul_assoc]
  rw [ha, verticalBlock, twist_mul, d.block_rows k g.inputDistinct hU, twist,
    Matrix.mul_one, diag_sq]

/-- A vertical stream is specified by the local phase ratios times the
transposed shifted-residue entries. The coherent action on the symmetric
sector is exactly the exterior matrix with the two endpoint sign gates. -/
theorem vertical_stream (K : d.InputAlphabet k Ι) (L : d.Alphabet k Ω)
    (g : IntegerBoundary d) (u : d.Spectators k) (S : Matrix Ω Ι ℂ)
    (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (words : ∀ Q τ l P σ m, S (L.label Q τ l) (K.label P σ m) =
      ((v.pathSign Q τ P σ : ℤ) : ℂ) * physicalEntry u Q τ P σ) :
    S * v.symmetricIn K = v.symmetricOut L * v.verticalBlock k := by
  have hw : ∀ Q τ l P σ m,
      twist (v.liftOut L) (v.liftIn K) S (L.label Q τ l) (K.label P σ m) =
        physicalEntry u Q τ P σ := by
    intro Q τ l P σ m
    rw [twist_apply, liftOut_at, liftIn_at, words, v.pathSign_eq]
    change scalar _ * (scalar _ * _) * scalar _ = _
    generalize τ.sign * v.rowSign Q = a
    generalize σ.sign * v.colSign P = b
    rw [scalar_mul]
    calc
      _ = (scalar a * scalar a) * (scalar b * scalar b) * physicalEntry u Q τ P σ := by ring
      _ = _ := by rw [scalar_sq, scalar_sq, one_mul, one_mul]
  have h := ordered_stream K L g u _ (twist_columns _ _ hS) hU hw
  rw [sandwich] at h
  change _ = signed L * d.block k at h
  have hh := congrArg (twist (v.liftOut L) v.colSign) h
  rw [← twist_mul _ (v.liftIn K), twist_twice, ← twist_mul _ v.rowSign] at hh
  exact hh

end Physical
end Fourier.SignedWindow.Data
