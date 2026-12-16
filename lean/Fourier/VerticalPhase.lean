import Fourier.SignedWindow

/-!
# The vertical insertion phase

The contents in this file are *physical* contents, before transposition.
Both reference orders are decreasing in these contents, with the optional
star last. The phase accumulated by a path, multiplied by the two permutation
signs in the transposed formula, is independent of both presented orders.
-/

noncomputable section
namespace Fourier.VerticalPhase
open Equiv
open scoped Classical
variable {k : ℕ}


/-- The two cumulative counts of the signed content multiset S minus R. -/
structure Counts where
  gt : ℤ → ℤ
  ge : ℤ → ℤ

def flag (p : Prop) [Decidable p] : ℤ := if p then 1 else 0
def old (p : Option ℤ) := flag (p ≠ none)
def star (p : Option ℤ) := flag (p = none)
def count (p : Fin k → Option ℤ) := (Finset.univ.filter fun i => p i = none).card
def boundary (B : Counts) (q : ℤ) (p : Option ℤ) : ℤ := B.gt q + p.elim 0 B.ge

/-- Earlier output `x` contributes to the current two thresholds. -/
def past (x q : ℤ) (p : Option ℤ) : ℤ :=
  flag (q < x) + flag (p ≠ none ∧ p ≤ some x)

/-- Later input `y` contributes to the current two thresholds only if old. -/
def future (q : ℤ) (p y : Option ℤ) : ℤ :=
  flag (some q < y) + flag (p ≠ none ∧ p ≤ y)

/-- The exponent at step j, including the old-letter denominator sign.
The two triangular sums expand the past outputs and future old inputs in D. -/
def step (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) (j : Fin k) : ℤ :=
  old (p j) + boundary B (q j) (p j) +
    (∑ i ∈ Finset.Iio j, past (q i) (q j) (p j)) +
    ∑ i ∈ Finset.Ioi j, future (q j) (p j) (p i)

/-- The final phase exponent, evaluated on a reference order. -/
def exponent (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) : ℤ :=
  (1 + (count p : ℤ)) * ((k : ℤ) - count p) + ∑ i, boundary B (q i) (p i)

def sign (n : ℤ) : ℤˣ := (-1 : ℤˣ) ^ n

private theorem sign_add (a b : ℤ) : sign (a + b) = sign a * sign b := zpow_add _ _ _

private theorem sign_sum {ι : Type} (s : Finset ι) (f : ι → ℤ) :
    sign (∑ i ∈ s, f i) = ∏ i ∈ s, sign (f i) := by
  induction s using Finset.induction_on with
  | empty => simp [sign]
  | @insert i s hi ih => rw [Finset.sum_insert hi, sign_add, ih, Finset.prod_insert hi]

/-- Pair cancellation after including the two signs from the transposed
alternating vectors. Only star–old pairs contribute a residual minus sign. -/
private theorem pair (x z : ℤ) (p y : Option ℤ) (h : p ≠ y) :
    sign (past x z y + future x p y) *
      (if z < x then (1 : ℤˣ) else -1) * (if y < p then (1 : ℤˣ) else -1) =
      sign (star p * old y + star y * old p) := by
  have ho : sign (flag (z < x)) * (if z < x then (1 : ℤˣ) else -1) = -1 := by
    by_cases hx : z < x <;> simp [flag, hx, sign]
  have hm : sign (flag (y ≠ none ∧ y ≤ some x)) * sign (flag (some x < y)) =
      sign (old y) := by
    cases y with
    | none => simp [flag, old, sign]
    | some t =>
      rcases le_or_gt t x with ht | ht
      · simp [flag, ht, not_lt.mpr ht, old, sign]
      · simp [flag, ht, not_le.mpr ht, old, sign]
  unfold past future
  rw [sign_add, sign_add, sign_add]
  calc
    _ = (sign (flag (z < x)) * (if z < x then (1 : ℤˣ) else -1)) *
        (sign (flag (y ≠ none ∧ y ≤ some x)) * sign (flag (some x < y))) *
        sign (flag (p ≠ none ∧ p ≤ y)) * (if y < p then (1 : ℤˣ) else -1) := by ac_rfl
    _ = _ := by
      rw [ho, hm]
      cases p <;> cases y
      · contradiction
      · simp [flag, old, star, sign]
      · simp [flag, old, star, sign]
      · rename_i a b
        rcases le_or_gt a b with hab | hab
        · simp [flag, old, star, sign, hab, not_lt.mpr hab]
        · simp [flag, old, star, sign, hab, not_le.mpr hab]


private theorem stars (p : Fin k → Option ℤ) : ∑ i, star (p i) = (count p : ℤ) := by
  simpa only [star, flag, count] using
    (Finset.sum_boole (R := ℤ) (fun i => p i = none) Finset.univ)

private theorem olds (p : Fin k → Option ℤ) : ∑ i, old (p i) = (k : ℤ) - count p := by
  have h : ∀ i, old (p i) + star (p i) = 1 := by
    intro i
    by_cases he : p i = none <;> simp [old, star, flag, he]
  rw [eq_sub_iff_add_eq, ← stars, ← Finset.sum_add_distrib]
  simp [h]

private theorem residual (p : Fin k → Option ℤ) :
    (∑ i, ∑ j ∈ Finset.Ioi i, (star (p i) * old (p j) + star (p j) * old (p i))) =
      (count p : ℤ) * ((k : ℤ) - count p) := by
  have swap : (∑ i, ∑ j ∈ Finset.Ioi i, star (p j) * old (p i)) =
      ∑ j, ∑ i ∈ Finset.Iio j, star (p j) * old (p i) := Finset.sum_comm' (by simp)
  simp only [Finset.sum_add_distrib]
  rw [swap, ← Finset.sum_add_distrib, ← olds, ← stars, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum, ← Finset.sum_union (by
    exact Finset.disjoint_left.mpr fun j hj hj' =>
      (Finset.mem_Ioi.mp hj).not_gt (Finset.mem_Iio.mp hj'))]
  have hu : Finset.Ioi i ∪ Finset.Iio i = Finset.univ.erase i := by
    ext j
    simp only [Finset.mem_union, Finset.mem_Ioi, Finset.mem_Iio,
      Finset.mem_erase, Finset.mem_univ, and_true]
    omega
  rw [hu, Finset.sum_erase_eq_sub (Finset.mem_univ i)]
  by_cases he : p i = none <;> simp [star, old, flag, he]

private theorem sign_pairs (q : Fin k → ℤ) (p : Fin k → Option ℤ)
    (τ σ : Perm (Fin k))
    (ho : ∀ i j, τ i < τ j ↔ q j < q i)
    (hi : ∀ i j, σ i < σ j ↔ p j < p i) (inj : Function.Injective p) :
    sign (∑ i, ∑ j ∈ Finset.Ioi i, (past (q i) (q j) (p j) + future (q i) (p i) (p j))) *
      τ.sign * σ.sign = sign ((count p : ℤ) * ((k : ℤ) - count p)) := by
  rw [← residual, τ.sign_eq_prod_prod_Ioi, σ.sign_eq_prod_prod_Ioi]
  simp only [sign_sum, ← Finset.prod_mul_distrib]
  refine Finset.prod_congr rfl fun i _ => Finset.prod_congr rfl fun j hij => ?_
  simp only [ho, hi]
  exact pair _ _ _ _ (inj.ne (Finset.mem_Ioi.mp hij).ne)

private theorem step_sum (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) :
    ∑ j, step B q p j =
      (((k : ℤ) - count p) + ∑ i, boundary B (q i) (p i)) +
      ∑ i, ∑ j ∈ Finset.Ioi i, (past (q i) (q j) (p j) + future (q i) (p i) (p j)) := by
  have hp : (∑ j, ∑ i ∈ Finset.Iio j, past (q i) (q j) (p j)) =
      ∑ i, ∑ j ∈ Finset.Ioi i, past (q i) (q j) (p j) := Finset.sum_comm' (by simp)
  simp only [step, Finset.sum_add_distrib, hp, olds, add_assoc]

/-- Formula (2), before sorting the two boundary sums. The permutation
orders compare physical coordinates in reverse because transposition
negates all finite contents. The star is last in this order. -/
theorem vertical_phase (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ)
    (τ σ : Perm (Fin k))
    (ho : ∀ i j, τ i < τ j ↔ q j < q i)
    (hi : ∀ i j, σ i < σ j ↔ p j < p i) (inj : Function.Injective p) :
    (∏ j, sign (step B q p j)) * τ.sign * σ.sign = sign (exponent B q p) := by
  rw [← sign_sum, step_sum, sign_add, mul_assoc, mul_assoc, ← mul_assoc _ τ.sign,
    sign_pairs q p τ σ ho hi inj, ← sign_add]
  congr 1
  unfold exponent
  ring


/-- Current signed content counts, including all previously emitted letters
and all future nonstar inputs. -/
def current (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) (j : Fin k) : Counts where
  gt x := B.gt x + (∑ i ∈ Finset.Iio j, flag (x < q i)) +
    ∑ i ∈ Finset.Ioi j, flag (some x < p i)
  ge x := B.ge x + (∑ i ∈ Finset.Iio j, flag (x ≤ q i)) +
    ∑ i ∈ Finset.Ioi j, flag (some x ≤ p i)

theorem step_star (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) (j : Fin k)
    (h : p j = none) : step B q p j = (current B q p j).gt (q j) := by
  simp [step, current, h, old, boundary, past, future, flag]

theorem step_old (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) (j : Fin k)
    {y : ℤ} (h : p j = some y) :
    step B q p j = 1 + (current B q p j).gt (q j) + (current B q p j).ge y := by
  simp [step, current, h, old, boundary, past, future, flag, Finset.sum_add_distrib]
  ring

/-- The same formula assigns a positive sign on a detour. -/
theorem detour (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ) (j : Fin k)
    (h : p j = some (q j))
    (hm : (current B q p j).ge (q j) = (current B q p j).gt (q j) - 1) :
    sign (step B q p j) = 1 := by
  rw [step_old _ _ _ _ h, hm]
  generalize (current B q p j).gt (q j) = n
  rw [show 1 + n + (n - 1) = n + n by ring, sign_add, ← sq, Int.units_sq]

theorem exponent_perm (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ)
    (τ σ : Perm (Fin k)) : exponent B (q ∘ τ) (p ∘ σ) = exponent B q p := by
  have hs : (count (p ∘ σ) : ℤ) = count p := by
    rw [← stars, ← stars]
    exact Equiv.sum_comp σ (fun i => star (p i))
  simp only [exponent, hs, boundary, Finset.sum_add_distrib, Function.comp_apply]
  rw [Equiv.sum_comp τ (fun i => B.gt (q i)), Equiv.sum_comp σ (fun i => (p i).elim 0 B.ge)]

/-- Input reference order for transposition, with finite contents decreasing
and the star last. -/
def StarLast (p : Fin k → Option ℤ) : Prop := ∀ i j, i < j ↔ p j < p i

theorem StarLast.injective {p : Fin k → Option ℤ} (h : StarLast p) :
    Function.Injective p := by
  intro i j he
  rcases lt_trichotomy i j with hij | hij | hij
  · have hh := (h i j).mp hij
    rw [he] at hh
    cases hp : p j <;> simp [hp] at hh
  · exact hij
  · have hh := (h j i).mp hij
    rw [he] at hh
    cases hp : p j <;> simp [hp] at hh

theorem sorted_phase (B : Counts) {q : Fin k → ℤ} {p : Fin k → Option ℤ}
    (hq : StrictAnti q) (hp : StarLast p) (τ σ : Perm (Fin k)) :
    (∏ j, sign (step B (q ∘ τ) (p ∘ σ) j)) * τ.sign * σ.sign = sign (exponent B q p) := by
  exact (vertical_phase B (q ∘ τ) (p ∘ σ) τ σ (fun _ _ => hq.lt_iff_gt.symm)
    (fun i j => hp (σ i) (σ j)) (hp.injective.comp σ.injective)).trans
      (congrArg sign (exponent_perm B q p τ σ))


open Triangular

def transposed (q : Fin k → ℤ) : Fin k → ℝ := fun i => -(q i : ℝ)
def transposedIn (p : Fin k → Option ℤ) : Fin k → Option ℝ :=
  fun i => (p i).map fun y => -(y : ℝ)

/-- Phase of the vertical path after removing the alternating input sign.
The output sign is dealt with by the determinant sum. -/
def correction (B : Counts) (q : Fin k → ℤ) (p : Fin k → Option ℤ)
    (τ σ : Perm (Fin k)) : ℤˣ :=
  (∏ j, sign (step B (q ∘ τ) (p ∘ σ) j)) * σ.sign

theorem correction_eq (B : Counts) {q : Fin k → ℤ} {p : Fin k → Option ℤ}
    (hq : StrictAnti q) (hp : StarLast p) (τ σ : Perm (Fin k)) :
    correction B q p τ σ = sign (exponent B q p) * τ.sign := by
  rw [← sorted_phase B hq hp τ σ, correction]
  generalize ∏ j, sign (step B (q ∘ τ) (p ∘ σ) j) = a
  calc
    _ = a * σ.sign * (τ.sign * τ.sign) := by rw [← sq, Int.units_sq, mul_one]
    _ = _ := by ac_rfl

/-- The physical symmetric coefficient is positive on every legal order. -/
def symmetric (q : Fin k → ℤ) (τ : Perm (Fin k)) : ℝ :=
  root (transposed q ∘ τ) / Real.sqrt (k.factorial : ℝ)

theorem symmetric_pos (q : Fin k → ℤ) (τ : Perm (Fin k))
    (l : Legal (transposed q ∘ τ)) : 0 < symmetric q τ :=
  div_pos (root_pos _ l) (Real.sqrt_pos_of_pos (by exact_mod_cast Nat.factorial_pos k))

/-- Complete signed path sum for the transposed kernel, with the old input
and output permutation signs removed. The only remaining sign multiplying
the reference determinant is the endpoint expression (2). -/
theorem vertical_sum (B : Counts) {q : Fin k → ℤ} {p : Fin k → Option ℤ}
    (hq : StrictAnti q) (hp : StarLast p) (τ : Perm (Fin k))
    (l : Legal (transposed q ∘ τ)) (a b : Fin k → ℝ) :
    (∑ σ : Perm (Fin k) with Admissible (transposed q ∘ τ) (transposedIn p) σ,
      ((correction B q p τ σ : ℤ) : ℝ) *
      clearedW (transposed q ∘ τ) (transposedIn p) (a ∘ τ) b σ) =
      ((sign (exponent B q p) : ℤ) : ℝ) * symmetric q τ *
        (wired (transposed q) (transposedIn p) a b).det := by
  have hi : Function.Injective (transposed q) := by
    intro i j he
    apply hq.injective
    simpa [transposed] using he
  have hs : (((τ.sign : ℤ) : ℝ)) ^ 2 = 1 := by
    rw [← Int.cast_pow, ← Units.val_pow_eq_pow_val, Int.units_sq]
    simp
  simp only [correction_eq B hq hp, ← Finset.mul_sum, signed_window_boundary _ _ a b hi τ l,
    V, symmetric, Units.val_mul, Int.cast_mul]
  calc
    _ = ((τ.sign : ℤ) : ℝ) ^ 2 * (((sign (exponent B q p) : ℤ) : ℝ) *
          (root (transposed q ∘ τ) / Real.sqrt (k.factorial : ℝ)) *
          (wired (transposed q) (transposedIn p) a b).det) := by ring
    _ = _ := by rw [hs, one_mul]

end Fourier.VerticalPhase
