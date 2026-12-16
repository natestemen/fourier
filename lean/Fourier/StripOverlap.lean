import Fourier.StripAction
import Fourier.PieriMove

/-!
# Endpoint factors and overlap of two signed strip vectors

Coordinates follow `Strip.Orientation`: they are physical contents for
vertical strips and negated contents for horizontal strips. Use the
increasing-content gauge for each strip separately. Prepending the old
letter and appending the new one share the same middle amplitude. No
sorting of the two endpoints relative to that middle is assumed.
-/

noncomputable section
namespace Fourier.Strip.Orientation
open Equiv Triangular
open scoped Classical

variable {h : ℕ} (s : Orientation)

/-- Inversion sign for one ordered pair of contents. -/
def pairSign (x y : ℝ) : ℝ := if y < x then s.phase else 1

/-- One oriented pair including its positive square root. -/
def pairWeight (x y : ℝ) : ℝ := s.pairSign x y * Real.sqrt (1 - (y - x)⁻¹)

def wordSign (w : Fin h → ℝ) : ℝ :=
  ∏ i, ∏ j, if i < j then s.pairSign (w i) (w j) else 1

/-- The actual coefficient indexed by the presented word, with the
permutation sign measured relative to increasing contents. -/
def wordCoeff (w : Fin h → ℝ) : ℝ :=
  (∏ i, ∏ j, if i < j then s.pairWeight (w i) (w j) else 1) /
    Real.sqrt (h.factorial : ℝ)

theorem wordCoeff_eq_root (w : Fin h → ℝ) :
    s.wordCoeff w = s.wordSign w * (root w / Real.sqrt (h.factorial : ℝ)) := by
  rw [wordCoeff, wordSign, root, ← mul_div_assoc, ← Finset.prod_mul_distrib]
  congr 1
  refine Finset.prod_congr rfl fun i _ => ?_
  rw [← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hij : i < j <;> simp [factor, pairWeight, hij]

theorem wordSign_sq (w : Fin h → ℝ) : s.wordSign w ^ 2 = 1 := by
  simp only [wordSign, ← Finset.prod_pow]
  refine Finset.prod_eq_one fun i _ => Finset.prod_eq_one fun j _ => ?_
  unfold pairSign
  cases s <;> split_ifs <;> simp [phase]

private theorem vertical_sign {D : Fin h → ℝ} (sorted : StrictMono D) (τ : Perm (Fin h)) :
    vertical.wordSign (D ∘ τ) = ((Perm.sign τ : ℤ) : ℝ) := by
  rw [wordSign, Perm.sign_eq_prod_prod_Ioi]
  simp only [Units.coe_prod, Int.cast_prod]
  refine Finset.prod_congr rfl fun i _ => ?_
  have he : Finset.Ioi i = Finset.univ.filter fun j => i < j := by ext; simp
  rw [he, Finset.prod_filter]
  refine Finset.prod_congr rfl fun j _ => ?_
  by_cases hlt : i < j
  · rcases lt_or_gt_of_ne (τ.injective.ne hlt.ne) with hh | hh
    · simp [pairSign, hlt, hh, sorted.lt_iff_lt, not_lt.mpr hh.le]
    · simp [pairSign, phase, hlt, hh, sorted.lt_iff_lt, not_lt.mpr hh.le]
  · simp [hlt]

/-- Agreement with the amplitudes used by the tableau eigenvector proof. -/
theorem wordCoeff_eq_coeff {D : Fin h → ℝ} (sorted : StrictMono D) (τ : Perm (Fin h)) :
    s.wordCoeff (D ∘ τ) = s.coeff D τ := by
  rw [wordCoeff_eq_root]
  cases s with
  | vertical => rw [vertical_sign sorted]; rfl
  | horizontal => simp [wordSign, pairSign, phase, coeff, H]

theorem wordCoeff_sq (D : Fin h → ℝ) (τ : Perm (Fin h)) :
    s.wordCoeff (D ∘ τ) ^ 2 = V D τ ^ 2 := by
  rw [wordCoeff_eq_root, mul_pow, wordSign_sq, one_mul, V, mul_pow]
  have hs : (((Perm.sign τ : ℤ) : ℝ)) ^ 2 = 1 := by
    rw [← Int.cast_pow, ← Units.val_pow_eq_pow_val, Int.units_sq]
    simp
  rw [hs, one_mul]

/-- First and last coefficients include the factorial quotient. -/
def first (D : Fin h → ℝ) (p : ℝ) : ℝ :=
  (∏ i, s.pairWeight p (D i)) / Real.sqrt ((h : ℝ) + 1)

def last (D : Fin h → ℝ) (q : ℝ) : ℝ :=
  (∏ i, s.pairWeight (D i) q) / Real.sqrt ((h : ℝ) + 1)

private theorem factorial_root (h : ℕ) :
    Real.sqrt ((h+1).factorial : ℝ) =
      Real.sqrt ((h : ℝ) + 1) * Real.sqrt (h.factorial : ℝ) := by
  rw [Nat.factorial_succ, Nat.cast_mul, Nat.cast_add, Nat.cast_one, Real.sqrt_mul (by positivity)]

theorem wordCoeff_cons (D : Fin h → ℝ) (p : ℝ) :
    s.wordCoeff (Fin.cons p D : Fin (h+1) → ℝ) = s.first D p * s.wordCoeff D := by
  rw [wordCoeff, Fin.prod_univ_succ, first, wordCoeff, factorial_root]
  simp only [Fin.prod_univ_succ, Fin.cons_zero, Fin.cons_succ, Fin.not_lt_zero, Fin.succ_pos,
    Fin.succ_lt_succ_iff, if_false, if_true, one_mul, div_mul_div_comm]

theorem wordCoeff_snoc (D : Fin h → ℝ) (q : ℝ) :
    s.wordCoeff (Fin.snoc D q : Fin (h+1) → ℝ) = s.wordCoeff D * s.last D q := by
  rw [wordCoeff, Fin.prod_univ_castSucc, last, wordCoeff, factorial_root]
  simp only [Fin.prod_univ_castSucc, Fin.snoc_last, Fin.snoc_castSucc,
    Fin.castSucc_lt_castSucc_iff, Fin.castSucc_lt_last, not_lt.mpr (Fin.le_last _),
    if_false, if_true, Finset.prod_const_one, mul_one, Finset.prod_mul_distrib, div_mul_div_comm]
  rw [mul_comm (Real.sqrt ((h : ℝ) + 1))]

theorem first_perm (D : Fin h → ℝ) (p : ℝ) (τ : Perm (Fin h)) :
    s.first (D ∘ τ) p = s.first D p := by
  unfold first
  rw [← Equiv.prod_comp τ (fun i => s.pairWeight p (D i))]
  rfl

theorem last_perm (D : Fin h → ℝ) (q : ℝ) (τ : Perm (Fin h)) :
    s.last (D ∘ τ) q = s.last D q := by
  unfold last
  rw [← Equiv.prod_comp τ (fun i => s.pairWeight (D i) q)]
  rfl

/-- The signed first-p and last-q factors in the increasing gauge.
The horizontal case uses negated contents and has positive phase. -/
theorem first_formula (D : Fin h → ℝ) (p : ℝ) :
    s.first D p = s.phase ^ (Finset.univ.filter (fun j => D j < p)).card *
      (∏ j, Real.sqrt (1 + (p - D j)⁻¹)) / Real.sqrt ((h : ℝ) + 1) := by
  have eq (j : Fin h) : 1 - (D j - p)⁻¹ = 1 + (p - D j)⁻¹ := by
    rw [← neg_sub p (D j), inv_neg, sub_neg_eq_add]
  simp only [first, pairWeight, pairSign, eq, Finset.prod_mul_distrib,
    ← Finset.prod_filter, Finset.prod_const]

theorem last_formula (D : Fin h → ℝ) (q : ℝ) :
    s.last D q = s.phase ^ (Finset.univ.filter (fun j => q < D j)).card *
      (∏ j, Real.sqrt (1 - (q - D j)⁻¹)) / Real.sqrt ((h : ℝ) + 1) := by
  simp only [last, pairWeight, pairSign, Finset.prod_mul_distrib,
    ← Finset.prod_filter, Finset.prod_const]

/-- The two endpoint conditions pick out the same normalized middle
vector. Their overlap therefore has no residual multiplicity. -/
theorem overlap (D : Fin h → ℝ) (sep : Separated D) (p q : ℝ) :
    (∑ τ : Perm (Fin h), s.wordCoeff (Fin.cons p (D ∘ τ) : Fin (h+1) → ℝ) *
      s.wordCoeff (Fin.snoc (D ∘ τ) q : Fin (h+1) → ℝ)) = s.first D p * s.last D q := by
  have eq (τ : Perm (Fin h)) : s.wordCoeff (Fin.cons p (D ∘ τ) : Fin (h+1) → ℝ) *
      s.wordCoeff (Fin.snoc (D ∘ τ) q : Fin (h+1) → ℝ) =
      s.first D p * s.last D q * V D τ ^ 2 := by
    rw [wordCoeff_cons, wordCoeff_snoc, first_perm, last_perm, ← wordCoeff_sq s D τ]
    ring
  simp only [eq, ← Finset.mul_sum, sum_V_sq D sep, mul_one]

theorem overlap_legal (D : Fin h → ℝ) (sep : Separated D) (p q : ℝ) :
    (∑ τ : Perm (Fin h) with Legal (D ∘ (τ : Perm (Fin h))),
      s.wordCoeff (Fin.cons p (D ∘ τ) : Fin (h+1) → ℝ) *
      s.wordCoeff (Fin.snoc (D ∘ τ) q : Fin (h+1) → ℝ)) = s.first D p * s.last D q := by
  rw [← overlap s D sep p q, Finset.sum_filter]
  refine Finset.sum_congr rfl fun τ _ => ?_
  split
  · rfl
  · rename_i bad
    have hz := root_zero _ (sep.permute D τ) bad
    rw [wordCoeff_cons, wordCoeff_snoc]
    simp [wordCoeff_eq_root, hz]

end Fourier.Strip.Orientation

namespace Fourier.Strip.Interval
open Equiv Contents Triangular Word Young
open scoped Classical Matrix

variable {n h : ℕ} {μ : Shape n} (A B : Interval n (h+1)) (M : Interval n h)
  (s : Orientation) (u : W n) (D : Fin h → ℝ) (p q : ℝ)
  (X Y : Fin (h+1) → ℝ) (π ρ : Perm (Fin (h+1)))

private def frontPerm (τ : Perm (Fin h)) : Perm (Fin (h+1)) := Perm.decomposeFin.symm (0, τ)

private theorem factors_front (δ : Perm (Fin (h+1))) (hd : δ 0 = π 0) :
    ∃ τ, δ = π * frontPerm τ := by
  obtain ⟨⟨j, τ⟩, e⟩ := Perm.decomposeFin.symm.surjective (π⁻¹ * δ)
  have hj : j = 0 := by
    have t := congrArg (fun σ : Perm (Fin (h+1)) => σ 0) e
    simpa [hd] using t
  subst j
  exact ⟨τ, (by rw [frontPerm, e, mul_inv_cancel_left])⟩

private theorem append_front
    (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ)) (τ : Perm (Fin h)) :
    X ∘ (π * frontPerm τ : Perm (Fin (h+1))) =
      (Fin.cons p (D ∘ τ) : Fin (h+1) → ℝ) := by
  funext i
  change (X ∘ π) (frontPerm τ i) = _
  rw [xπ]
  cases i using Fin.cases <;> simp [frontPerm]

private theorem append_back
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ)) (τ : Perm (Fin h)) :
    Y ∘ (ρ * fixLast τ : Perm (Fin (h+1))) =
      (Fin.snoc (D ∘ τ) q : Fin (h+1) → ℝ) := by
  funext i
  change (Y ∘ ρ) (fixLast τ i) = _
  rw [yρ]
  cases i using Fin.lastCases <;> simp [fixLast_cast, fixLast_last]

private theorem word_out {k : ℕ} (I : Interval n k) (Z : Fin k → ℝ) (τ : Perm (Fin k))
    (a : Fin n) (ha : a ∉ Set.range I.slot) : I.word s u Z τ a = u a :=
  Function.extend_apply' _ _ _ ha

private theorem left_word (ax : ∀ j : Fin h, A.slot j.succ = M.slot j)
    (up : u (A.slot 0) = s.physical p)
    (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ)) (τ : Perm (Fin h)) :
    A.word s u X (π * frontPerm τ) = M.word s u D τ := by
  funext i
  by_cases hi : i ∈ Set.range A.slot
  · obtain ⟨j, rfl⟩ := hi
    rw [inside]
    change s.physical ((X ∘ (π * frontPerm τ : Perm (Fin (h+1)))) j) = _
    rw [append_front D p X π xπ τ]
    cases j using Fin.cases with
    | zero =>
      have hn : A.slot 0 ∉ Set.range M.slot := by
        rintro ⟨j, hj⟩
        rw [← ax] at hj
        exact j.succ_ne_zero (A.inj hj)
      rw [word_out s u M D τ _ hn, up, Fin.cons_zero]
    | succ j => rw [ax, inside, Fin.cons_succ]; rfl
  · have hn : i ∉ Set.range M.slot := by
      rintro ⟨j, rfl⟩
      exact hi ⟨j.succ, ax j⟩
    rw [word_out s u A X _ _ hi, word_out s u M D _ _ hn]

private theorem right_word (by' : ∀ j : Fin h, B.slot j.castSucc = M.slot j)
    (uq : u (B.slot (Fin.last h)) = s.physical q)
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ)) (τ : Perm (Fin h)) :
    B.word s u Y (ρ * fixLast τ) = M.word s u D τ := by
  funext i
  by_cases hi : i ∈ Set.range B.slot
  · obtain ⟨j, rfl⟩ := hi
    rw [inside]
    change s.physical ((Y ∘ (ρ * fixLast τ : Perm (Fin (h+1)))) j) = _
    rw [append_back D q Y ρ yρ τ]
    cases j using Fin.lastCases with
    | last =>
      have hn : B.slot (Fin.last h) ∉ Set.range M.slot := by
        rintro ⟨j, hj⟩
        rw [← by'] at hj
        exact j.castSucc_ne_last (B.inj hj)
      rw [word_out s u M D τ _ hn, uq, Fin.snoc_last]
    | cast j => rw [by', inside, Fin.snoc_castSucc]; rfl
  · have hn : i ∉ Set.range M.slot := by
      rintro ⟨j, rfl⟩
      exact hi ⟨j.castSucc, by' j⟩
    rw [word_out s u B Y _ _ hi, word_out s u M D _ _ hn]

private theorem vanish {k : ℕ} (I : Interval n k) (Z : Fin k → ℝ) (w : W n)
    (h : w ∉ Set.range (I.word s u Z)) : I.amplitude s u Z w = 0 := by
  refine Finset.sum_eq_zero fun τ _ => if_neg ?_
  exact fun he => h ⟨τ, he.symm⟩

/-- Outside the common word range a nonzero product is impossible.
Inside it both factors see precisely the same ordering of D. -/
theorem overlap_term (ax : ∀ j : Fin h, A.slot j.succ = M.slot j)
    (by' : ∀ j : Fin h, B.slot j.castSucc = M.slot j) (leftOut : A.slot 0 ∉ Set.range B.slot)
    (up : u (A.slot 0) = s.physical p) (uq : u (B.slot (Fin.last h)) = s.physical q)
    (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ))
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
    (sx : StrictMono X) (sy : StrictMono Y)
    (dx : Separated X) (dy : Separated Y) (sep : Separated D) (w : W n) :
    A.amplitude s u X w * B.amplitude s u Y w =
      s.first D p * s.last D q * (M.amplitude s u D w) ^ 2 := by
  by_cases hw : w ∈ Set.range (M.word s u D)
  · obtain ⟨τ, rfl⟩ := hw
    have eL := A.on_word s u dx (π * frontPerm τ)
    have eR := B.on_word s u dy (ρ * fixLast τ)
    rw [left_word A M s u D p X π ax up xπ τ, ← s.wordCoeff_eq_coeff sx,
      append_front D p X π xπ τ, s.wordCoeff_cons, s.first_perm] at eL
    rw [right_word B M s u D q Y ρ by' uq yρ τ, ← s.wordCoeff_eq_coeff sy,
      append_back D q Y ρ yρ τ, s.wordCoeff_snoc, s.last_perm] at eR
    have hsq : s.coeff D τ ^ 2 = s.wordCoeff (D ∘ τ) ^ 2 := by
      rw [s.wordCoeff_sq]
      cases s with
      | vertical => rfl
      | horizontal => exact H_sq sep τ
    rw [eL, eR, on_word _ _ _ sep, hsq]
    ring
  · rw [vanish s u M D w hw, zero_pow (by decide : (2:ℕ) ≠ 0), mul_zero]
    by_cases hA : w ∈ Set.range (A.word s u X)
    · by_cases hB : w ∈ Set.range (B.word s u Y)
      · obtain ⟨δ, rfl⟩ := hA
        obtain ⟨γ, eq⟩ := hB
        have e := congrFun eq (A.slot 0)
        rw [word_out s u B Y γ _ leftOut, up, inside] at e
        have hx : X (π 0) = p := congrFun xπ 0
        have eh := sx.injective ((s.physical_inj e.symm).trans hx.symm)
        obtain ⟨τ, rfl⟩ := factors_front π δ eh
        exact (hw ⟨τ, (left_word A M s u D p X π ax up xπ τ).symm⟩).elim
      · rw [vanish s u B Y w hB, mul_zero]
    · rw [vanish s u A X w hA, zero_mul]

/-- The overlap in the actual Young tableau space, with one common
decreasing middle filling certifying that no norm was lost. -/
theorem overlap (ax : ∀ j : Fin h, A.slot j.succ = M.slot j)
    (by' : ∀ j : Fin h, B.slot j.castSucc = M.slot j) (leftOut : A.slot 0 ∉ Set.range B.slot)
    (up : u (A.slot 0) = s.physical p) (uq : u (B.slot (Fin.last h)) = s.physical q)
    (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ))
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
    (sx : StrictMono X) (sy : StrictMono Y)
    (dx : Separated X) (dy : Separated Y) (sep : Separated D)
    (seed : Perm (Fin h)) (sorted : StrictAnti (D ∘ seed))
    (T : Tableau μ) (start : eigen μ T = M.word s u D seed) :
    (restrict μ (A.amplitude s u X)) ⬝ᵥ (restrict μ (B.amplitude s u Y)) =
      s.first D p * s.last D q := by
  have he := M.norm_sq s u sep seed sorted T start
  simp only [restrict, Function.comp_apply] at he
  simp only [dotProduct, restrict, Function.comp_apply,
    overlap_term A B M s u D p q X Y π ρ ax by' leftOut up uq xπ yρ sx sy dx dy sep,
    ← Finset.mul_sum, he, mul_one]

/-- On a star step the shorter signed strip fixes the last slot. Its
overlap with the extended strip is exactly the last-box coefficient.
The shorter strip can be empty. -/
theorem star_overlap (slots : ∀ j : Fin h, B.slot j.castSucc = M.slot j)
    (uq : u (B.slot (Fin.last h)) = s.physical q)
    (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
    (sd : StrictMono D) (sy : StrictMono Y) (sep : Separated D) (dy : Separated Y)
    (seed : Perm (Fin h)) (sorted : StrictAnti (D ∘ seed))
    (T : Tableau μ) (start : eigen μ T = M.word s u D seed) :
    (restrict μ (M.amplitude s u D)) ⬝ᵥ (restrict μ (B.amplitude s u Y)) = s.last D q := by
  have term (w : W n) : M.amplitude s u D w * B.amplitude s u Y w =
      (M.amplitude s u D w) ^ 2 * s.last D q := by
    by_cases hw : w ∈ Set.range (M.word s u D)
    · obtain ⟨τ,rfl⟩ := hw
      have ext := B.on_word s u dy (ρ * fixLast τ)
      rw [right_word B M s u D q Y ρ slots uq yρ τ, ← s.wordCoeff_eq_coeff sy,
        append_back D q Y ρ yρ τ, s.wordCoeff_snoc, s.last_perm, s.wordCoeff_eq_coeff sd] at ext
      rw [ext, M.on_word s u sep, sq, mul_assoc]
    · rw [vanish s u M D w hw, zero_mul, zero_pow (by decide : (2:ℕ) ≠ 0), zero_mul]
  have he := M.norm_sq s u sep seed sorted T start
  simp only [restrict, Function.comp_apply] at he
  simp only [dotProduct, restrict, Function.comp_apply, term, ← Finset.sum_mul, he, one_mul]

end Fourier.Strip.Interval

namespace Fourier.Strip.Orientation
open scoped Classical

variable {h : ℕ} (s : Orientation) (D : Fin h → ℝ) (p q : ℝ)

/-- The numerator of the old-letter update in physical contents, with its
own inversion sign. For a horizontal strip the sign is identically one. -/
def firstNumerator : ℝ :=
  s.phase ^ (Finset.univ.filter (fun i => D i < p)).card *
    ∏ i, Real.sqrt (1 - s.phase / (s.physical p - s.physical (D i)))

/-- This factor is also the signed update of the star amplitude. -/
def lastNumerator (q : ℝ) : ℝ :=
  s.phase ^ (Finset.univ.filter (fun i => q < D i)).card *
    ∏ i, Real.sqrt (1 + s.phase / (s.physical q - s.physical (D i)))

private theorem ratio (a b : ℝ) :
    s.phase / (s.physical a - s.physical b) = -(a - b)⁻¹ := by
  cases s with
  | vertical => simp [phase, physical, div_eq_mul_inv]
  | horizontal =>
    have he : -a - -b = -(a - b) := by ring
    simp only [phase, physical, he, one_div, inv_neg]

theorem first_scaled :
    Real.sqrt ((h : ℝ) + 1) * s.first D p = s.firstNumerator D p := by
  rw [first_formula, mul_div_cancel₀ _ (by positivity)]
  simp only [firstNumerator, ratio, sub_neg_eq_add]

theorem last_scaled :
    Real.sqrt ((h : ℝ) + 1) * s.last D q = s.lastNumerator D q := by
  rw [last_formula, mul_div_cancel₀ _ (by positivity)]
  simp only [lastNumerator, ratio, ← sub_eq_add_neg]

theorem scaled_overlap :
    ((h : ℝ) + 1) * s.phase ^ h * (s.first D p * s.last D q) =
      s.phase ^ h * s.firstNumerator D p * s.lastNumerator D q := by
  rw [← first_scaled, ← last_scaled]
  calc
    _ = Real.sqrt ((h : ℝ) + 1) ^ 2 * s.phase ^ h * (s.first D p * s.last D q) := by
      rw [Real.sq_sqrt (by positivity)]
    _ = _ := by ring

end Fourier.Strip.Orientation

namespace Fourier.Young.PieriMove
open Equiv Contents Strip Triangular
open scoped Classical Matrix

variable {n h : ℕ}

variable (μ : Shape (n+1)) (m : Fin n) (hk : m.val + (h+1) = n)
  (s : Orientation) (u : Word.W (n+1))
  (D : Fin h → ℝ) (p q : ℝ) (X Y : Fin (h+1) → ℝ)
  (π ρ : Perm (Fin (h+1)))
  (up : u m.castSucc = s.physical p) (uq : u (Fin.last n) = s.physical q)
  (xπ : X ∘ π = (Fin.cons p D : Fin (h+1) → ℝ))
  (yρ : Y ∘ ρ = (Fin.snoc D q : Fin (h+1) → ℝ))
  (sx : StrictMono X) (sy : StrictMono Y)
  (dx : Separated X) (dy : Separated Y) (sep : Separated D)
  (seed : Perm (Fin h)) (sorted : StrictAnti (D ∘ seed))
  (T : Tableau μ) (start : eigen μ T = (middle m h hk).word s u D seed)

include up uq xπ yρ sx sy dx dy sep sorted start

theorem active_overlap :
    restrict μ ((left m (h+1) hk).amplitude s u X) ⬝ᵥ
      restrict μ ((right m (h+1) hk).amplitude s u Y) = s.first D p * s.last D q := by
  exact Interval.overlap _ _ (middle m h hk) s u D p q X Y π ρ
    (left_middle m hk) (right_middle m hk) (left_out m hk)
    (by rw [left_first, up]) (by rw [right_last, uq])
    xπ yρ sx sy dx dy sep seed sorted T start

/-- The active move on the actual Young vectors, including both endpoint
phases and the smaller-cycle character. This is K before multiplying by
the ordinary one-box row and column normalizations. -/
theorem active_entry (ne : q ≠ p) :
    K μ m (restrict μ ((left m (h+1) hk).amplitude s u X))
      (restrict μ ((right m (h+1) hk).amplitude s u Y)) =
      s.phase ^ h * s.firstNumerator D p * s.lastNumerator D q /
        (s.physical q - s.physical p) := by
  have hmove := interval_identity μ m hk s u u dx dy
  dsimp only at hmove
  rw [uq, up, active_overlap μ m hk s u D p q X Y π ρ up uq xπ yρ sx sy dx dy sep seed sorted T start,
    Nat.cast_add, Nat.cast_one, Nat.add_sub_cancel, s.scaled_overlap] at hmove
  rw [eq_div_iff (sub_ne_zero.mpr (s.physical_inj.ne ne)), mul_comm]
  exact hmove

end Fourier.Young.PieriMove
