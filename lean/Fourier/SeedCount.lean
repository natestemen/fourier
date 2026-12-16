import Fourier.Exterior

/-!
# The duplicate-key budget for antisymmetrization

On a bad seed, replacing one repeated key by an arbitrary extra
key is injective if the two positions are retained. This gives the
quadratic collision bound without division and covers zero particles.
-/

noncomputable section
open scoped Classical
namespace Fourier.Exterior.Seed
open Equiv

abbrev Keys (k M : ℕ) := Fin k → Fin M
abbrev Bad (k M : ℕ) := {x : Keys k M // ¬ Function.Injective x}

variable {k M : ℕ}

theorem repeats (x : Bad k M) : ∃ p : Fin k × Fin k,
    p.1 ≠ p.2 ∧ x.val p.1 = x.val p.2 := by
  have h := x.property
  unfold Function.Injective at h
  push Not at h
  obtain ⟨i,j,eq,ne⟩ := h
  exact ⟨(i,j),ne,eq⟩

def pair (x : Bad k M) := (repeats x).choose

def replace (x : Bad k M × Fin M) : (Fin k × Fin k) × Keys k M :=
  (pair x.1,Function.update x.1.val (pair x.1).1 x.2)

def undo (u : (Fin k × Fin k) × Keys k M) :=
  (Function.update u.2 u.1.1 (u.2 u.1.2),u.2 u.1.1)

theorem recover (x : Bad k M) (a : Fin M) : undo (replace (x,a)) = (x.val,a) := by
  have ne : (pair x).1 ≠ (pair x).2 := (repeats x).choose_spec.1
  have eq : x.val (pair x).1 = x.val (pair x).2 := (repeats x).choose_spec.2
  simp only [undo,replace,Function.update_of_ne ne.symm,Function.update_self,
    Function.update_idem,← eq, Function.update_eq_self]

theorem replace_inj : Function.Injective (replace (k := k) (M := M)) := by
  rintro ⟨x,a⟩ ⟨y,b⟩ he
  have e := congrArg undo he
  rw [recover,recover] at e
  exact Prod.ext (Subtype.ext (Prod.mk.inj e).1) (Prod.mk.inj e).2

theorem collision (k M : ℕ) :
    Fintype.card (Bad k M) * M ≤ k^2 * Fintype.card (Keys k M) := by
  have h := Fintype.card_le_of_injective _ (replace_inj (k := k) (M := M))
  simpa only [Fintype.card_prod,Fintype.card_fin,pow_two] using h

def weight (k M : ℕ) := (Real.sqrt (Fintype.card (Keys k M) : ℝ))⁻¹

theorem count_pos (k : ℕ) (m : 0 < M) : 0 < (Fintype.card (Keys k M) : ℝ) := by
  letI : NeZero M := ⟨m.ne'⟩
  exact_mod_cast Fintype.card_pos

theorem cost (k : ℕ) (m : 0 < M) :
    (Fintype.card (Bad k M) : ℝ) * weight k M ^ 2 * M ≤ (k:ℝ)^2 := by
  have pos := count_pos k m
  have c : (Fintype.card (Bad k M) : ℝ)*M ≤ k^2 * (Fintype.card (Keys k M) : ℝ) := by
    exact_mod_cast collision k M
  rw [weight,inv_pow,Real.sq_sqrt pos.le,mul_right_comm,← div_eq_mul_inv]
  exact (div_le_iff₀ pos).mpr c

theorem budget {p h w : ℕ} (cap : k ≤ 2^h) (fit : 2*h + 2*p ≤ w) :
    (Fintype.card (Bad k (2^w)) : ℝ) * weight k (2^w) ^ 2 ≤ ((2:ℝ)^p)⁻¹ ^ 2 := by
  have h1 := cost k (show 0 < (2:ℕ)^w by positivity)
  have h2 : (k : ℝ)^2 * ((2:ℝ)^p)^2 ≤ (2:ℝ)^w := by
    calc
      _ ≤ ((2:ℝ)^h)^2 * ((2:ℝ)^p)^2 := by gcongr; exact_mod_cast cap
      _ = 2^(2*h+2*p) := by rw [pow_add,mul_comm 2 h,mul_comm 2 p,pow_mul,pow_mul]
      _ ≤ _ := pow_le_pow_right₀ (by norm_num) fit
  rw [inv_pow,← one_div,le_div_iff₀ (by positivity)]
  apply le_of_mul_le_mul_right _ (show (0:ℝ) < 2^w by positivity)
  rw [one_mul,mul_right_comm]
  rw [Nat.cast_pow,Nat.cast_ofNat] at h1
  refine le_trans ?_ h2
  exact mul_le_mul_of_nonneg_right h1 (by positivity)

end Fourier.Exterior.Seed
