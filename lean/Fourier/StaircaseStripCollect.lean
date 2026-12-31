import Fourier.StaircaseStripSequence

/-!
# Final register contents and the order written on the output tape
-/

noncomputable section
namespace Fourier.Staircase.Peel
open Equiv CliffordT Strip Triangular FiniteExterior

namespace Stock
variable {r : ℕ} {a : Plan} (D : Stock a r)

def exhausted : Stock a r where
  lines := {
    lo := D.lines.lo
    hi := D.lines.lo
    le := fun _ => le_rfl
    gap := fun {i _} h => (D.lines.le i).trans_lt (D.lines.gap h) }
  fits := { grid := D.lower_lt, capacity := D.fits.capacity }
  spare := D.spare

theorem end_drop (i : D.lines.Active) : (D.drop i).exhausted = D.exhausted := rfl

theorem empty {z : Fin 0 → ℕ} (e : D.lines.Lists z) : D.exhausted = D := by
  refine fixed _ (fun _ => rfl) ?_
  intro i
  have le : D.lines.hi i ≤ D.lines.lo i := by
    by_contra! h
    obtain ⟨j,_⟩ := (e.range _).mpr ⟨i,h,le_rfl⟩
    exact Fin.elim0 j
  exact congrArg (raise a.d) (le_antisymm (D.lines.le i) le)

end Stock

namespace Tape

variable {h k d : ℕ} (e : Fin k ↪ Fin h) (w : words h d) (z : Fin k → ℕ)

def write : words h d := Function.extend e (Stock.raise d ∘ z) w

theorem written (i : Fin k) : write e w z (e i) = Stock.raise d (z i) :=
  e.injective.extend_apply _ _ _

theorem untouched {j : Fin h} (out : j ∉ Set.range e) : write e w z j = w j :=
  Function.extend_apply' _ _ _ out

theorem zero (f : Fin 0 ↪ Fin h) (q : Fin 0 → ℕ) : write f w q = w :=
  funext fun _ => untouched _ _ _ (by rintro ⟨i,_⟩; exact Fin.elim0 i)

variable (f : Fin (k+1) ↪ Fin h) (q : Fin (k+1) → ℕ)
    (i : Fin (k+1)) (τ : Perm (Fin k))

theorem off : f 0 ∉ Set.range (rest f) := by
  rintro ⟨i,hi⟩
  exact Fin.succ_ne_zero _ (f.injective hi)

theorem after (free : ∀ j, w (f j) = fun _ => false) (v : Bits (d+1)) (j : Fin k) :
    Function.update w (f 0) v (rest f j) = fun _ => false := by
  exact (Function.update_of_ne (f.injective.ne (Fin.succ_ne_zero j)) v w).trans (free j.succ)

theorem collect :
    write f w (q ∘ prepend i τ) =
      write (rest f) (Function.update w (f 0) (Stock.raise d (q i))) ((q ∘ i.succAbove) ∘ τ) := by
  funext j
  by_cases hit : j ∈ Set.range f
  · obtain ⟨l,rfl⟩ := hit
    rw [written]
    cases l using Fin.cases with
    | zero => rw [untouched _ _ _ (off f),Function.update_self,Function.comp_apply,Peel.first]
    | succ l =>
      rw [Function.comp_apply,Peel.rest]
      exact (written (rest f) (Function.update w (f 0) (Stock.raise d (q i)))
        ((q ∘ i.succAbove) ∘ τ) l).symm
  · have out : j ∉ Set.range (rest f) := by
      rintro ⟨l,hl⟩
      exact hit ⟨_,hl⟩
    rw [untouched _ _ _ hit,untouched _ _ _ out,Function.update_of_ne (fun he => hit ⟨_,he.symm⟩)]

end Tape

variable {k : ℕ} (s : Orientation)
theorem zero_coeff (q : Fin 0 → ℝ) (τ : Perm (Fin 0)) : s.coeff q τ = 1 := by
  rw [Subsingleton.elim τ 1]
  cases s <;> simp [Orientation.coeff,V,H,root]

theorem divide {E : Type*} [AddCommMonoid E] [Module ℂ E]
    {r : ℕ} {B : Lines r} {z : Fin (k+1) → ℕ} (list : B.Lists z) (o : ℕ)
    (F : Perm (Fin (k+1)) → E) :
    (∑ τ, (s.coeff (Lines.labels o z) τ : ℂ) • F τ) =
      ∑ i : B.Active, (coefficient s (Lines.labels o z) (list.rank i) : ℂ) •
        ∑ τ, (s.coeff (Lines.labels o (z ∘ (list.rank i).succAbove)) τ : ℂ) •
          F (prepend (list.rank i) τ) := by
  rw [← Equiv.sum_comp (orders k) (fun τ => (s.coeff (Lines.labels o z) τ : ℂ) • F τ),
    Fintype.sum_prod_type]
  change (∑ i, ∑ τ, (s.coeff (Lines.labels o z) (prepend i τ) : ℂ) • F (prepend i τ)) = _
  simp only [split_coeff _ _ s (list.spaced o),Complex.ofReal_mul,mul_smul,← Finset.smul_sum]
  symm
  refine Fintype.sum_of_injective _ list.rank_injective _ _ ?_ (fun _ => rfl)
  intro j hj
  simp [coefficient,list.unavailable o j hj]

end Fourier.Staircase.Peel
