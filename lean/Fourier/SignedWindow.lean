import Fourier.Exterior
import Fourier.SingularWindow

/-!
# From signed window sums to the coherent exterior transform

Forced wires are kept in the ambient order. The physical output alphabet
need contain only the legal presented words and may contain other labels.
Unitarity and the computed amplitudes on just the legal words force the
entire column, including zeros on every other label.
-/

noncomputable section
namespace Fourier.SignedWindow
open Equiv Exterior Triangular
open scoped Matrix Classical

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ}

/-- Optional finite contents allow a distinguished star. Its position is
that of the corresponding input label, so the label order fixes the gauge. -/
structure Data (α β : Type) where
  q : β → ℝ
  p : α → Option ℝ
  row : β → ℝ
  col : α → ℝ

namespace Data

variable (d : Data α β)

def forceIn (a : α) : Prop := ∃ b, d.p a = some (d.q b)
def forceOut (b : β) : Prop := ∃ a, d.p a = some (d.q b)

abbrev In (k : ℕ) := {P : Basis α k // ∀ a, d.forceIn a → a ∈ P.val}
abbrev Out (k : ℕ) := {Q : Basis β k // ∀ b, d.forceOut b → b ∈ Q.val}

/-- The common one-particle matrix with +1 wires at coincident contents. -/
def particle : Matrix β α ℂ :=
  Matrix.of fun b a => ((if d.p a = some (d.q b) then 1 else
    if d.forceOut b ∨ d.forceIn a then 0 else
    d.row b * (d.col a * bare (d.q b) (d.p a)) : ℝ) : ℂ)

/-- The restriction to logical states containing all forced wires. -/
def block (k : ℕ) : Matrix (d.Out k) (d.In k) ℂ :=
  (compound k d.particle).submatrix Subtype.val Subtype.val

def rows (Q : d.Out k) : Fin k → ℝ := d.q ∘ word Q.val
def cols (P : d.In k) : Fin k → Option ℝ := d.p ∘ word P.val

private theorem in_word {ι : Type} [LinearOrder ι] (P : Basis ι k) {a : ι}
    (h : a ∈ P.val) : ∃ i, word P i = a := by
  obtain ⟨i, hi⟩ := (P.val.orderIsoOfFin P.property).surjective ⟨a, h⟩
  exact ⟨i, congrArg Subtype.val hi⟩

private theorem forced_row (Q : d.Out k) (P : d.In k) (i : Fin k) :
    forcedRow (d.rows Q) (d.cols P) i ↔ d.forceOut (word Q.val i) := by
  constructor
  · rintro ⟨j, hj⟩
    exact ⟨word P.val j, hj⟩
  · rintro ⟨a, ha⟩
    obtain ⟨j, rfl⟩ := in_word P.val (P.property a ⟨word Q.val i, ha⟩)
    exact ⟨j, ha⟩

private theorem forced_col (Q : d.Out k) (P : d.In k) (j : Fin k) :
    forcedCol (d.rows Q) (d.cols P) j ↔ d.forceIn (word P.val j) := by
  constructor
  · rintro ⟨i, hi⟩
    exact ⟨word Q.val i, hi⟩
  · rintro ⟨b, hb⟩
    obtain ⟨i, rfl⟩ := in_word Q.val (Q.property b ⟨word P.val j, hb⟩)
    exact ⟨i, hb⟩


theorem block_entry (Q : d.Out k) (P : d.In k) :
    d.block k Q P =
      ((wired (d.rows Q) (d.cols P) (d.row ∘ word Q.val) (d.col ∘ word P.val)).det : ℂ) := by
  let W := wired (d.rows Q) (d.cols P) (d.row ∘ word Q.val) (d.col ∘ word P.val)
  have h : d.particle.submatrix (word Q.val) (word P.val) = Complex.ofRealHom.mapMatrix W := by
    ext i j
    change d.particle (word Q.val i) (word P.val j) = (W i j : ℂ)
    simp only [W, wired, kernel, particle, Matrix.of_apply, d.forced_row, d.forced_col]
    rfl
  change (d.particle.submatrix (word Q.val) (word P.val)).det = Complex.ofRealHom W.det
  rw [h, RingHom.map_det]

/-- A missing forced output leaves an identically zero column in the minor. -/
theorem missing_row (inj : Function.Injective d.q) (Q : Basis β k) (P : d.In k)
    (hm : Q ∉ Set.range (Subtype.val : d.Out k → Basis β k)) :
    compound k d.particle Q P.val = 0 := by
  have hn : ¬ ∀ b, d.forceOut b → b ∈ Q.val := fun h => hm ⟨⟨Q,h⟩, rfl⟩
  push Not at hn
  obtain ⟨b, ⟨a, ha⟩, hb⟩ := hn
  obtain ⟨j, rfl⟩ := in_word P.val (P.property a ⟨b,ha⟩)
  apply Matrix.det_eq_zero_of_column_eq_zero j
  intro i
  have hn : d.p (word P.val j) ≠ some (d.q (word Q i)) := by
    intro hh
    have he := inj (Option.some.inj (ha.symm.trans hh))
    exact hb (he.symm ▸ Q.val.orderEmbOfFin_mem Q.property i)
  have hf : d.forceIn (word P.val j) := ⟨b, ha⟩
  simp [particle, hn, hf]

/-- A missing forced input similarly gives a zero row. -/
theorem missing_col (inj : Function.Injective d.p) (Q : d.Out k) (P : Basis α k)
    (hm : P ∉ Set.range (Subtype.val : d.In k → Basis α k)) :
    compound k d.particle Q.val P = 0 := by
  have hn : ¬ ∀ a, d.forceIn a → a ∈ P.val := fun h => hm ⟨⟨P,h⟩, rfl⟩
  push Not at hn
  obtain ⟨a, ⟨b, hb⟩, ha⟩ := hn
  obtain ⟨i, rfl⟩ := in_word Q.val (Q.property b ⟨a,hb⟩)
  apply Matrix.det_eq_zero_of_row_eq_zero i
  intro j
  have hn : d.p (word P j) ≠ some (d.q (word Q.val i)) := by
    intro hh
    have he := inj (hb.trans hh.symm)
    exact ha (he.symm ▸ P.val.orderEmbOfFin_mem P.property j)
  have hf : d.forceOut (word Q.val i) := ⟨a, hb⟩
  simp [particle, hn, hf]

variable [Fintype α] [Fintype β]

theorem block_columns (k : ℕ) (inj : Function.Injective d.q)
    (h : d.particleᴴ * d.particle = 1) :
    (d.block k)ᴴ * d.block k = 1 := by
  ext P P'
  have hh := congrArg (fun M => M P.val P'.val) (compound_columns k h)
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply] at hh
  rw [Matrix.mul_apply]
  trans ∑ Q, star (compound k d.particle Q P.val) * compound k d.particle Q P'.val
  · apply Fintype.sum_of_injective Subtype.val Subtype.val_injective
    · intro Q hQ
      rw [d.missing_row inj Q P' hQ, mul_zero]
    · intro Q
      rfl
  · simpa [Matrix.one_apply, Subtype.ext_iff] using hh

theorem block_rows (k : ℕ) (inj : Function.Injective d.p)
    (h : d.particle * d.particleᴴ = 1) :
    d.block k * (d.block k)ᴴ = 1 := by
  ext Q Q'
  have hh := congrArg (fun M => M Q.val Q'.val) (compound_rows k h)
  simp only [Matrix.mul_apply, Matrix.conjTranspose_apply] at hh
  rw [Matrix.mul_apply]
  trans ∑ P, compound k d.particle Q.val P * star (compound k d.particle Q'.val P)
  · apply Fintype.sum_of_injective Subtype.val Subtype.val_injective
    · intro P hP
      rw [d.missing_col inj Q P hP, zero_mul]
    · intro P
      rfl
  · simpa [Matrix.one_apply, Subtype.ext_iff] using hh


/-- An output alphabet can contain additional sectors. Only legal words
are required to have distinct physical encodings. -/
structure Alphabet (k : ℕ) (Ω : Type) where
  label : (Q : d.Out k) → (τ : Perm (Fin k)) → Legal (d.rows Q ∘ τ) → Ω
  unique : ∀ {Q Q' τ τ' l l'}, label Q τ l = label Q' τ' l' → Q = Q' ∧ τ = τ'

variable {d} {Ω : Type} (L : d.Alphabet k Ω)

/-- The physical signed vector of each output subset. -/
def signed : Matrix Ω (d.Out k) ℂ :=
  Matrix.of fun ω Q => ∑ τ : Perm (Fin k),
    if l : Legal (d.rows Q ∘ τ) then
      if ω = L.label Q τ l then (V (d.rows Q) τ : ℂ) else 0
    else 0

omit [LinearOrder α] [Fintype α] [Fintype β] in
theorem signed_at (Q Q' : d.Out k) (τ : Perm (Fin k)) (l : Legal (d.rows Q ∘ τ)) :
    signed L (L.label Q τ l) Q' = if Q = Q' then (V (d.rows Q) τ : ℂ) else 0 := by
  rw [signed, Matrix.of_apply, Finset.sum_eq_single_of_mem τ (Finset.mem_univ τ)]
  · by_cases h : Q = Q'
    · subst Q'
      simp [l]
    · have hn (l') : L.label Q τ l ≠ L.label Q' τ l' := fun hh => h (L.unique hh).1
      simp [h, hn]
  · intro σ _ hn
    have he (l') : L.label Q τ l ≠ L.label Q' σ l' :=
      fun hh => hn (L.unique hh).2.symm
    simp [he]

variable [Fintype Ω]

omit [LinearOrder α] [Fintype α] [Fintype β] in
private theorem signed_bra {I : Type} (S : Matrix Ω I ℂ) (Q : d.Out k) (P : I) :
    ((signed L)ᴴ * S) Q P = ∑ τ : Perm (Fin k),
      if l : Legal (d.rows Q ∘ τ) then
        (V (d.rows Q) τ : ℂ) * S (L.label Q τ l) P else 0 := by
  rw [Matrix.mul_apply]
  simp only [Matrix.conjTranspose_apply, signed, Matrix.of_apply, star_sum, Finset.sum_mul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun τ _ => ?_
  by_cases l : Legal (d.rows Q ∘ τ)
  · simp [l, ite_mul, apply_ite star]
  · simp [l]

omit [LinearOrder α] [Fintype α] [Fintype β] in
/-- Any map with the computed coefficients has the given compression. -/
theorem compress {I : Type} (S : Matrix Ω I ℂ) (C : Matrix (d.Out k) I ℂ)
    (sep : ∀ Q : d.Out k, Separated (d.rows Q))
    (h : ∀ Q τ l P, S (L.label Q τ l) P = (V (d.rows Q) τ : ℂ) * C Q P) :
    (signed L)ᴴ * S = C := by
  ext Q P
  rw [signed_bra]
  trans (∑ τ : Perm (Fin k) with Legal (d.rows Q ∘ (τ : Perm (Fin k))), V (d.rows Q) τ ^ 2 : ℝ) * (C Q P : ℂ)
  · rw [Complex.ofReal_sum, Finset.sum_mul, Finset.sum_filter]
    refine Finset.sum_congr rfl fun τ _ => ?_
    by_cases l : Legal (d.rows Q ∘ τ) <;> simp [l, h, sq, mul_assoc]
  · rw [sum_legal_V_sq _ (sep Q)]
    simp

omit [LinearOrder α] [Fintype α] [Fintype β] in
theorem signed_columns (sep : ∀ Q : d.Out k, Separated (d.rows Q)) :
    (signed L)ᴴ * signed L = 1 := by
  apply compress L _ _ sep
  intro Q τ l Q'
  simp [signed_at, Matrix.one_apply, mul_ite]


private theorem zero_of_gram {I J : Type} [Fintype I] [Fintype J]
    [DecidableEq I] [DecidableEq J] {R : Matrix J I ℂ} (h : Rᴴ * R = 0) : R = 0 := by
  apply Matrix.toEuclideanLin.injective
  rw [map_zero]
  apply LinearMap.ext
  intro x
  apply (inner_self_eq_zero (𝕜 := ℂ)).mp
  rw [← LinearMap.adjoint_inner_right, ← Matrix.toEuclideanLin_conjTranspose_eq_adjoint,
    ← apply_mul, h, map_zero, LinearMap.zero_apply, inner_zero_right]

/-- If two isometries agree after projection onto the range of one of
them, no component of the other is left outside that range. -/
private theorem saturate {I J : Type} [Fintype I] [Fintype J]
    [DecidableEq I] [DecidableEq J] {S T : Matrix J I ℂ}
    (hS : Sᴴ * S = 1) (hT : Tᴴ * T = 1) (he : Tᴴ * S = 1) : S = T := by
  have ht := congrArg Matrix.conjTranspose he
  rw [Matrix.conjTranspose_mul, Matrix.conjTranspose_conjTranspose, Matrix.conjTranspose_one] at ht
  apply sub_eq_zero.mp
  apply zero_of_gram
  rw [Matrix.conjTranspose_sub, Matrix.sub_mul, Matrix.mul_sub, Matrix.mul_sub,
    hS, hT, he, ht, sub_self]

/-- Explicit mixed-kernel sum, retaining only paths that pass both tests. -/
def pathSum (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) : ℝ :=
  ∑ σ : Perm (Fin k) with Admissible (d.rows Q ∘ τ) (d.cols P) σ,
    clearedW (d.rows Q ∘ τ) (d.cols P) (d.row ∘ word Q.val ∘ τ) (d.col ∘ word P.val) σ

omit [Fintype α] [Fintype β] in
theorem pathSum_eq (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k)
    (s : Separated (d.rows Q)) (l : Legal (d.rows Q ∘ τ)) :
    (pathSum Q τ P : ℂ) = (V (d.rows Q) τ : ℂ) * d.block k Q P := by
  rw [d.block_entry, ← Complex.ofReal_mul]
  exact congrArg Complex.ofReal (signed_window_boundary _ _ (d.row ∘ word Q.val)
    (d.col ∘ word P.val) (s.injective _) τ l)

/-- An isometric stream whose legal entries are the mixed path sums has
no leakage into any other sector. This uses no premise about those other
entries. The output is the signed encoding of the restricted exterior power. -/
theorem no_leakage (S : Matrix Ω (d.In k) ℂ)
    (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (inj : Function.Injective d.q) (sep : ∀ Q : d.Out k, Separated (d.rows Q))
    (paths : ∀ Q τ l P, S (L.label Q τ l) P = (pathSum Q τ P : ℂ)) :
    S = signed L * d.block k := by
  have hc : (signed L)ᴴ * S = d.block k :=
    compress L S _ sep fun Q τ l P => (paths Q τ l P).trans (pathSum_eq Q τ P (sep Q) l)
  apply saturate hS
  · rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, ← Matrix.mul_assoc (signed L)ᴴ,
      signed_columns L sep, Matrix.one_mul, d.block_columns k inj hU]
  · rw [Matrix.conjTranspose_mul, Matrix.mul_assoc, hc, d.block_columns k inj hU]


/-- Canonical output encoding by full words, leaving collisions and illegal
orders in the ambient space. -/
def wordAlphabet (d : Data α β) (k : ℕ) : d.Alphabet k (Fin k → β) where
  label Q τ _ := reorder Q.val τ
  unique h := by
    have h' := (reorder_eq_iff _ _ _ _).mp h
    exact ⟨Subtype.ext h'.1, h'.2⟩

omit [LinearOrder α] [Fintype α] [Fintype β] in
theorem separated_of_contents (z : β → ℤ) (hz : Function.Injective z)
    (hc : ∀ b, d.q b = (z b : ℝ)) (Q : d.Out k) : Separated (d.rows Q) := by
  have he : d.rows Q = fun i => (z (word Q.val i) : ℝ) := by
    funext i
    exact hc _
  rw [he]
  exact separated_of_int (z ∘ word Q.val)
    (hz.comp (Q.val.val.orderEmbOfFin Q.val.property).injective)

/-- The same physical stream is implemented by the two signed *uniform*
word preparations and the tensor product of the common one-particle map,
restricting the logical registers to the forced sector. -/
theorem coherent_window (S : Matrix Ω (d.In k) ℂ)
    (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (inj : Function.Injective d.q) (sep : ∀ Q : d.Out k, Separated (d.rows Q))
    (paths : ∀ Q τ l P, S (L.label Q τ l) P = (pathSum Q τ P : ℂ)) :
    S = signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
      Subtype.val Subtype.val := by
  rw [sandwich]
  exact no_leakage L S hS hU inj sep paths

end Data
end Fourier.SignedWindow
