import Fourier.CausalSweep
import Fourier.VerticalStream

/-!
# Vertical phases on a causal sweep

At a fixed cut the signed counts see only the earlier outputs and later
inputs. The local exponent splits into the sum of a row term and a column
term, including the denominator sign of a finite input. The two diagonal
sign changes preserve orthogonality on every control word. Evaluating the
resulting network on selected orders gives precisely the vertical phase of
the corresponding path.
-/

noncomputable section
namespace Fourier.SignedWindow.Data.Physical
open Equiv Exterior CausalSweep VerticalPhase
open scoped Classical Matrix ComplexConjugate

variable {α β : Type} [LinearOrder α] [LinearOrder β] {d : Data α β} {k : ℕ}
  (v : d.Physical) (U : Controls α β k)

/-- Counts at a cut. No information about the two current labels is used. -/
def cutCounts (q : Fin k → β) (p : Fin k → α) (i : Fin k) : Counts :=
  current v.B (v.q ∘ q) (v.p ∘ p) i

private theorem cutCounts_eq (q q' : Fin k → β) (p p' : Fin k → α) (i : Fin k)
    (hq : ∀ j, j < i → q j = q' j) (hp : ∀ j, i < j → p j = p' j) :
    v.cutCounts q p i = v.cutCounts q' p' i := by
  have past_eq (f : ℤ → ℤ) :
      (∑ j ∈ Finset.Iio i, f (v.q (q j))) = ∑ j ∈ Finset.Iio i, f (v.q (q' j)) :=
    Finset.sum_congr rfl fun j hj => by rw [hq j (Finset.mem_Iio.mp hj)]
  have future_eq (f : Option ℤ → ℤ) :
      (∑ j ∈ Finset.Ioi i, f (v.p (p j))) = ∑ j ∈ Finset.Ioi i, f (v.p (p' j)) :=
    Finset.sum_congr rfl fun j hj => by rw [hp j (Finset.mem_Ioi.mp hj)]
  unfold cutCounts current
  congr 1
  · funext x
    exact congrArg₂ (· + ·)
      (congrArg (v.B.gt x + ·) (past_eq (fun y => flag (x < y))))
      (future_eq (fun y => flag (some x < y)))
  · funext x
    exact congrArg₂ (· + ·)
      (congrArg (v.B.ge x + ·) (past_eq (fun y => flag (x ≤ y))))
      (future_eq (fun y => flag (some x ≤ y)))

/-- Local phase as a product of the two diagonal factors. -/
def cutPhase (D : Counts) (b : β) (a : α) : ℤˣ :=
  sign (D.gt (v.q b)) * sign (old (v.p a) + (v.p a).elim 0 D.ge)

def decorate : Controls α β k := fun q p i =>
  Matrix.of fun b a => ((v.cutPhase (v.cutCounts q p i) b a : ℤ) : ℂ) * U q p i b a

theorem decorate_causal (c : Causal U) : Causal (v.decorate U) := by
  intro q q' p p' i hq hp
  unfold decorate
  rw [v.cutCounts_eq q q' p p' i hq hp, c q q' p p' i hq hp]

private theorem sign_dot (r s t : ℤˣ) (x y : ℂ) :
    conj (((↑(r * s) : ℤ) : ℂ) * x) * (((↑(r * t) : ℤ) : ℂ) * y) =
      (((s : ℤ) : ℂ) * ((t : ℤ) : ℂ)) * (conj x * y) := by
  have hr : ((r : ℤ) : ℂ) * ((r : ℤ) : ℂ) = 1 := by
    rw [← Int.cast_mul, ← Units.val_mul, Int.units_mul_self]
    simp
  simp only [Units.val_mul, Int.cast_mul, map_mul, map_intCast]
  calc
    _ = (((r : ℤ) : ℂ) * ((r : ℤ) : ℂ)) *
        ((((s : ℤ) : ℂ) * ((t : ℤ) : ℂ)) * (conj x * y)) := by ring
    _ = _ := by rw [hr, one_mul]

theorem decorate_columns [Fintype β] (h : ∀ q p i, (U q p i)ᴴ * U q p i = 1) :
    ∀ q p i, (v.decorate U q p i)ᴴ * v.decorate U q p i = 1 := by
  intro q p i
  ext a a'
  have he := congrArg (fun M => M a a') (h q p i)
  simp only [Matrix.mul_apply, Matrix.one_apply, Matrix.conjTranspose_apply, Complex.star_def] at he
  simp only [Matrix.mul_apply, Matrix.one_apply, Matrix.conjTranspose_apply, Complex.star_def,
    decorate, Matrix.of_apply, cutPhase, sign_dot, ← Finset.mul_sum, he]
  by_cases ha : a = a'
  · subst a'
    rw [if_pos rfl, mul_one, ← Int.cast_mul, ← Units.val_mul, Int.units_mul_self]
    simp
  · simp [ha]

theorem cutPhase_eq (q : Fin k → β) (p : Fin k → α) (i : Fin k) :
    v.cutPhase (v.cutCounts q p i) (q i) (p i) =
      sign (step v.B (v.q ∘ q) (v.p ∘ p) i) := by
  rw [cutPhase, cutCounts, show ∀ x y, sign x * sign y = sign (x + y) from
    fun x y => (zpow_add _ x y).symm]
  cases h : v.p (p i) with
  | none =>
    rw [step_star _ _ _ _ h]
    simp [old, flag]
  | some y =>
    rw [step_old _ _ _ _ h]
    simp only [old, flag, Option.elim_some, Function.comp_apply, ne_eq, reduceCtorEq,
      not_false_eq_true, if_true]
    congr 1
    ring

/-- All words, including repetitions and out-of-sector orders, are
covered by the same isometry statement. -/
theorem decorated_network_columns [Fintype β] (a₀ : α) (b₀ : β)
    (c : Causal U) (h : ∀ q p i, (U q p i)ᴴ * U q p i = 1) :
    (network (v.decorate U))ᴴ * network (v.decorate U) = 1 :=
  CausalSweep.columns a₀ b₀ _ (v.decorate_causal U c) (v.decorate_columns U h)

/-- Evaluating any decorated word pair supplies the product of local
phase signs, regardless of the support of the underlying network. -/
theorem network_decorate_word (q : Fin k → β) (p : Fin k → α) :
    network (v.decorate U) q p =
      (((∏ i, sign (step v.B (v.q ∘ q) (v.p ∘ p) i) : ℤˣ) : ℤ) : ℂ) * network U q p := by
  simp only [network, Matrix.of_apply, decorate, cutPhase_eq, Finset.prod_mul_distrib,
    Units.coe_prod, Int.cast_prod]

theorem network_decorate (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) (σ : Perm (Fin k)) :
    network (v.decorate U) (reorder Q.val τ) (reorder P.val σ) =
      ((v.pathSign Q τ P σ : ℤ) : ℂ) * network U (reorder Q.val τ) (reorder P.val σ) := by
  exact v.network_decorate_word U _ _

end Fourier.SignedWindow.Data.Physical
