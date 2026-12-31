import Fourier.StaircaseProfilePad

/-!
# Nested basis preparations and their assembly

The first pulse selects a matching. Conditional on this register, the
second pulse fills two tapes with a common amplitude profile. Only
the last, classical conversion needs a condition on occupied labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT

theorem cascade {n q : ℕ} {α β γ : Type} [Fintype α] [Fintype β] [Fintype γ]
    (P : Pulse q) (Q : Pulse n) (room : n ≤ q) (exit : Circuit q)
    (input : State q) (mark : α → State n) (full : α → β → γ → State n)
    (final : α → β → γ → State q)
    (u : α → ℂ) (v : β → γ → ℂ) (coeff : α → β → γ → ℂ)
    (first : P.exactOp input = ∑ a, u a • padded room (blank _) (mark a))
    (second : ∀ a, Q.exactOp (mark a) = ∑ b, ∑ c, v b c • full a b c)
    (weight : ∀ a b c, v b c * u a = coeff a b c)
    (last : ∀ a b c, coeff a b c ≠ 0 →
      eval exit (padded room (blank _) (full a b c)) = final a b c) :
    ((P.thenDo (Q.room room)).thenDo (Pulse.literal exit)).exactOp input =
      ∑ a, ∑ b, ∑ c, coeff a b c • final a b c := by
  rw [Pulse.step,Pulse.step,Pulse.literal_at,first,map_sum,map_sum]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [map_smul,map_smul,padded_at,second,map_sum,map_sum,Finset.smul_sum]
  refine Finset.sum_congr rfl fun b _ => ?_
  rw [map_sum,map_sum,Finset.smul_sum]
  refine Finset.sum_congr rfl fun c _ => ?_
  rw [map_smul,map_smul,smul_smul,mul_comm,weight]
  by_cases nz : coeff a b c = 0
  · rw [nz,zero_smul,zero_smul]
  · rw [last a b c nz]

end Fourier.Staircase.Profile
