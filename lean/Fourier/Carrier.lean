import Mathlib.Data.Complex.BigOperators
import Mathlib.Data.Fintype.BigOperators
import Mathlib.Data.Real.Sqrt
import Mathlib.Tactic.FieldSimp
import Mathlib.Tactic.Positivity
import Mathlib.Tactic.Ring

/-!
# Carrier extraction on a direct sum of real representations

Assume the two real matrix-coefficient orthogonality identities. Compute
the extraction on arbitrary complex amplitudes, including copy and
reference labels. The proof works in carrier coordinates. It requires no
chosen initial index, no measurement and no projection onto a single copy.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Carrier

variable {G Λ : Type} {I : Λ → Type} [Fintype G] [∀ l, Fintype (I l)]

/-- The only representation-theoretic input is the unnormalized, real
Schur orthogonality relation, separately for like and unlike shapes. -/
structure Orthogonal (G : Type) {Λ : Type} (I : Λ → Type)
    [Fintype G] [∀ l, Fintype (I l)] where
  coeff : (l : Λ) → G → I l → I l → ℝ
  same : ∀ l (p q i j : I l),
    (∑ g : G, coeff l g p q * coeff l g i j) =
      if p = i ∧ q = j then (Fintype.card G : ℝ) / Fintype.card (I l) else 0
  other : ∀ l k, l ≠ k → ∀ (p q : I l) (i j : I k),
    (∑ g : G, coeff l g p q * coeff k g i j) = 0

/-- A copy register can have any shape-dependent multiplicity.
The independent label A can carry a reference or a saved-index register. -/
abbrev Input (I C : Λ → Type) (A : Type) :=
  (k : Λ) → C k → A → I k → ℂ

abbrev Output (I C : Λ → Type) (A : Type) :=
  (l : Λ) → I l → I l → Input I C A

variable (ρ : Orthogonal G I) {C : Λ → Type} {A : Type}

def factor (I : Λ → Type) [∀ l, Fintype (I l)] (l : Λ) : ℝ :=
  Real.sqrt (Fintype.card (I l)) / Fintype.card (I l)

/-- Product of uniform group preparation, controlled action and the real
Fourier transform. The two group normalizations combine into one denominator. -/
def extract (x : Input I C A) : Output I C A :=
  fun l p q k c a i =>
    ((Real.sqrt (Fintype.card (I l)) / (Fintype.card G : ℝ) : ℝ) : ℂ) *
    ∑ g : G, (ρ.coeff l g p q : ℂ) *
      ∑ j : I k, (ρ.coeff k g i j : ℂ) * x k c a j

def entry (l : Λ) (p q : I l) (k : Λ) (i j : I k) : ℝ :=
  (Real.sqrt (Fintype.card (I l)) / Fintype.card G) *
    ∑ g : G, ρ.coeff l g p q * ρ.coeff k g i j

theorem expand (x : Input I C A) (l : Λ) (p q : I l) (k : Λ)
    (c : C k) (a : A) (i : I k) :
    extract ρ x l p q k c a i =
      ∑ j : I k, (entry ρ l p q k i j : ℂ) * x k c a j := by
  simp only [extract, entry, Complex.ofReal_mul, Complex.ofReal_sum,
    Finset.mul_sum, Finset.sum_mul, ← mul_assoc]
  exact Finset.sum_comm

theorem extract_other (x : Input I C A) {l k : Λ} (h : l ≠ k)
    (p q : I l) (c : C k) (a : A) (i : I k) :
    extract ρ x l p q k c a i = 0 := by
  rw [expand]
  simp [entry, ρ.other l k h]

variable [Nonempty G]

theorem entry_same (l : Λ) (p q i j : I l) :
    entry ρ l p q l i j = if p = i ∧ q = j then factor I l else 0 := by
  rw [entry, ρ.same]
  split
  · have hG : (Fintype.card G : ℝ) ≠ 0 := by positivity
    unfold factor
    field_simp
  · rw [mul_zero]

/-- Every copy has the same maximally correlated pair on the two
remaining indices. The old carrier index appears as q. -/
theorem extract_same (x : Input I C A) (l : Λ) (p q : I l)
    (c : C l) (a : A) (i : I l) :
    extract ρ x l p q l c a i =
      if p = i then (factor I l : ℂ) * x l c a q else 0 := by
  rw [expand]
  by_cases h : p = i
  · rw [Finset.sum_eq_single q]
    · simp [entry_same, h]
    · intro j _ hne
      simp [entry_same, Ne.symm hne]
    · simp
  · simp [entry_same, h]

variable [Fintype Λ]

/-- The coefficients of the extraction kernel are real, so its conjugate
transpose uses the identical real entries with exchanged input/output roles. -/
def unextract (y : Output I C A) : Input I C A :=
  fun k c a j =>
    ∑ l : Λ, ∑ i : I k, ∑ p : I l, ∑ q : I l,
      (entry ρ l p q k i j : ℂ) * y l p q k c a i

omit [Fintype Λ] in
private theorem factor_sq (l : Λ) [Nonempty (I l)] :
    (Fintype.card (I l) : ℂ) * (factor I l : ℂ) * (factor I l : ℂ) = 1 := by
  have hd : 0 < (Fintype.card (I l) : ℝ) := by positivity
  have h : (Fintype.card (I l) : ℝ) * factor I l * factor I l = 1 := by
    rw [mul_assoc, ← sq, factor, div_pow, Real.sq_sqrt hd.le]
    field_simp
  exact_mod_cast h

theorem unextract_extract (x : Input I C A) :
    unextract ρ (extract ρ x) = x := by
  funext k c a j
  letI : Nonempty (I k) := ⟨j⟩
  unfold unextract
  rw [Finset.sum_eq_single k]
  · have step (i : I k) :
        (∑ p : I k, ∑ q : I k,
          (entry ρ k p q k i j : ℂ) * extract ρ x k p q k c a i) =
        (factor I k : ℂ) * ((factor I k : ℂ) * x k c a j) := by
      rw [Finset.sum_eq_single i]
      · rw [Finset.sum_eq_single j]
        · simp [entry_same, extract_same]
        · intro q _ hne
          simp [entry_same, hne]
        · simp
      · intro p _ hne
        simp [entry_same, hne]
      · simp
    simp_rw [step]
    rw [Finset.sum_const, Finset.card_univ, nsmul_eq_mul, ← mul_assoc,
      ← mul_assoc, factor_sq k, one_mul]
  · intro l _ hne
    simp [extract_other ρ x hne]
  · simp

omit [Nonempty G] in
/-- Verify the adjoint by the complex inner product on each copy block.
This coefficient equality also holds for arbitrary off-image outputs. -/
theorem adjoint_block (x : Input I C A) (y : Output I C A)
    (k : Λ) (c : C k) (a : A) :
    (∑ l : Λ, ∑ i : I k, ∑ p : I l, ∑ q : I l,
      conj (extract ρ x l p q k c a i) * y l p q k c a i) =
    ∑ j : I k, conj (x k c a j) * unextract ρ y k c a j := by
  simp only [expand, map_sum, map_mul, Complex.conj_ofReal,
    Finset.sum_mul, unextract, Finset.mul_sum]
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro l _
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro i _
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro p _
  conv_rhs => rw [Finset.sum_comm]
  refine Finset.sum_congr rfl ?_
  intro q _
  refine Finset.sum_congr rfl ?_
  intro j _
  ring

/-- The extraction preserves all inner products, including relative phases. -/
theorem isometry_block (x z : Input I C A) (k : Λ) (c : C k) (a : A) :
    (∑ l : Λ, ∑ i : I k, ∑ p : I l, ∑ q : I l,
      conj (extract ρ x l p q k c a i) * extract ρ z l p q k c a i) =
    ∑ j : I k, conj (x k c a j) * z k c a j := by
  rw [adjoint_block, unextract_extract]

/-! The exposed index may be permuted jointly with an auxiliary register.
Permutations act by pullback, so an amplitude at a new position is read
from the specified old position. -/

variable (π : (l : Λ) → Equiv.Perm (A × I l))

def onInput (x : Input I C A) : Input I C A :=
  fun k c a j => x k c (π k (a,j)).1 (π k (a,j)).2

def onOutput (y : Output I C A) : Output I C A :=
  fun l p q k c a i => y l p (π l (a,q)).2 k c (π l (a,q)).1 i

omit [Fintype Λ] in
/-- Even on superposed shapes and copies the new state lies in the exact
extraction image. This is the input promise needed for its physical adjoint. -/
theorem in_image (x : Input I C A) :
    onOutput π (extract ρ x) = extract ρ (onInput π x) := by
  funext l p q k c a i
  unfold onOutput
  by_cases h : l = k
  · subst l
    rw [extract_same, extract_same]
    rfl
  · rw [extract_other ρ _ h, extract_other ρ _ h]

def changeIndex (x : Input I C A) : Input I C A :=
  unextract ρ (onOutput π (extract ρ x))

theorem clean_change (x : Input I C A) :
    changeIndex ρ π x = onInput π x := by
  rw [changeIndex, in_image, unextract_extract]

/-- A known seed can be changed by transposing the two indicated indices
in the last Fourier register alone. The equal-seed case is included. -/
theorem replace_seed (s t : (l : Λ) → I l) (x : Input I C A)
    (k : Λ) (c : C k) (a : A) :
    changeIndex ρ (fun l => Equiv.prodCongr (Equiv.refl A) (Equiv.swap (s l) (t l)))
      x k c a (t k) = x k c a (s k) := by
  rw [clean_change]
  simp [onInput]

/-- The two endpoint representations may have different copy spaces.
An arbitrary complex matrix acts between those spaces at each shape, with
the carrier index and the auxiliary register as spectators. -/
def transport {D : Λ → Type} [∀ k, Fintype (C k)]
    (L : (k : Λ) → D k → C k → ℂ) (x : Input I C A) : Input I D A :=
  fun k d a j => ∑ c : C k, L k d c * x k c a j

theorem change_transport_restore {D : Λ → Type} [∀ k, Fintype (C k)]
    (L : (k : Λ) → D k → C k → ℂ) (x : Input I C A) :
    changeIndex ρ (fun l => (π l).symm) (transport L (changeIndex ρ π x)) =
      transport L x := by
  rw [clean_change, clean_change]
  funext k d a i
  simp [transport, onInput]

section Save

/-- A blank word swaps with a shape-index pair when the exposed index is
the requested seed. This is a permutation even off the clean promise. -/
def toggle {l : Λ} (s : I l) : Option (Sigma I) × I l → Option (Sigma I) × I l
  | (none, j) => (some ⟨l,j⟩, s)
  | (some ⟨k,q⟩, j) =>
    if h : k = l then
      if j = s then (none, h ▸ q) else (some ⟨k,q⟩, j)
    else (some ⟨k,q⟩, j)

omit [Fintype Λ] [∀ l, Fintype (I l)] in
theorem toggle_twice {l : Λ} (s : I l) : Function.Involutive (toggle s) := by
  rintro ⟨_ | ⟨k,q⟩, j⟩
  · simp [toggle]
  · by_cases h : k = l
    · subst k
      by_cases h' : j = s <;> simp [toggle, h']
    · simp [toggle, h]

def save (s : (l : Λ) → I l) (l : Λ) : Equiv.Perm (Option (Sigma I) × I l) :=
  ⟨toggle (s l), toggle (s l), toggle_twice (s l), toggle_twice (s l)⟩

/-- An arbitrary old index is saved *with* its shape, while the known seed
enters the original representation. No assumption on copy amplitudes is used. -/
theorem save_amplitude (s : (l : Λ) → I l) (x : Input I C (Option (Sigma I)))
    (k : Λ) (c : C k) (j : I k) :
    changeIndex ρ (save s) x k c (some ⟨k,j⟩) (s k) = x k c none j := by
  rw [clean_change]
  simp [onInput, save, toggle]

/-- On blank memory, all other outputs vanish, including mismatched shapes. -/
theorem save_support (s : (l : Λ) → I l) (x : Input I C (Option (Sigma I)))
    (hclean : ∀ k c m j, x k c (some m) j = 0)
    (k : Λ) (c : C k) (a : Option (Sigma I)) (i : I k)
    (h : ∀ j : I k, (a,i) ≠ (some ⟨k,j⟩, s k)) :
    changeIndex ρ (save s) x k c a i = 0 := by
  rw [clean_change]
  change x k c (toggle (s k) (a,i)).1 (toggle (s k) (a,i)).2 = 0
  cases ht : toggle (s k) (a,i) with
  | mk m j =>
    cases m with
    | some m => exact hclean k c m j
    | none =>
      have he := congrArg (toggle (s k)) ht
      rw [toggle_twice (s k) (a,i)] at he
      exact (h j he).elim

end Save
end Fourier.Carrier
