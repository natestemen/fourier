import Fourier.StaircaseBisectImages

/-!
# Gate and scratch prices of all bisection frames

All child gates are excluded from the local word. A frame can reuse
the same arithmetic tape at all of its local switch positions.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank Synthesis

variable {m n p r N : ℕ} (K : Routine)

def Tree.localWord (n m p : ℕ) : Tree r N → Circuit (width n m p r N)
  | .bank ls => program n (precision m p) K ls
  | .panel .. | .frame .. => []
  | .seq l t => l.localWord n m p ++ t.localWord n m p

theorem Tree.local_length (t : Tree r N) (ambient : n ≤ 2*m) :
    (t.localWord K n m p).length ≤ t.localCount * (gateFactor K * (sizeBits m+p)^5) := by
  induction t with
  | bank ls =>
    refine (length n (precision m p) K ls).trans ?_
    have d : 2 ≤ sizeBits m+p := by unfold sizeBits; omega
    have h := coordinate_width ambient
    have u : sizeBits m + precision m p ≤ (2+11)*(sizeBits m+p) := localBits_le le_rfl
    have w : sizeBits n+precision m p+4 ≤ 16*(sizeBits m+p) := by omega
    rw [gateFactor,Nat.mul_assoc (67000 + _),← Nat.mul_pow]
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left w 5))
  | seq l t hl ht =>
    rw [localWord,List.length_append,localCount,Nat.add_mul]
    exact Nat.add_le_add hl ht
  | panel | frame => exact Nat.zero_le _

structure RatesFit (R : Rates) : Prop where
  gate : (M : ℝ) * (gateFactor K : ℝ) ≤ R.gates
  tape : (spaceFactor : ℝ) ≤ R.space
  slots : 2 ≤ R.slotDegree

def Timely (R : Rates) (m p : ℕ) (c : Call) (ticks : ℕ) : Prop :=
  (ticks : ℝ) ≤ c.work * (R.time * ((sizeBits m+p : ℕ) : ℝ)^R.degree)

variable {K} {R : Rates} {t : Tree r N} {c : Call} {ticks : ℕ}

theorem Check.bill (h : Check c t) (ok : RatesFit K R)
    (ambient : n ≤ 2*m) (hv : c.Valid) (run : Timely R m p c ticks) :
    LocalCost R m p c (t.localWord K n m p).length ticks (tapeSize n m p) := by
  let D := sizeBits m + p
  have positive : 1 ≤ (D : ℝ) := by exact_mod_cast (show 1 ≤ D by unfold D sizeBits; omega)
  have work : c.work = c.width := by rcases h.kind with k|k <;> simp [Call.work,k]
  have live : 1 ≤ c.live := by
    have b : (1 : ℝ) ≤ c.width := by exact_mod_cast hv.1
    rcases h.kind with k|k <;> simpa [Call.live,k] using b
  have count := (t.local_length (p := p) K ambient).trans (Nat.mul_le_mul_right _ h.count)
  have tape : tapeSize n m p ≤ spaceFactor*D^2 := by
    have u : sizeBits m + precision m p ≤ (2+11)*D := localBits_le le_rfl
    have d : 2 ≤ D := by unfold D sizeBits; omega
    have w := coordinate_width ambient
    have bound : sizeBits n + precision m p + 4 ≤ 16*D := by omega
    rw [spaceFactor,Nat.mul_assoc,← Nat.mul_pow]
    exact (Switch.Pair.scratch_bound _ _).trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left bound 2))
  refine ⟨(Nat.cast_le.mpr count).trans ?_,run,(Nat.cast_le.mpr tape).trans ?_⟩
  · rw [work,Nat.cast_mul,Nat.cast_mul,Nat.cast_mul,Nat.cast_pow,mul_assoc,← mul_assoc (M : ℝ)]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul ok.gate (pow_le_pow_right₀ positive (by decide : 5 ≤ 7))
        (by positivity) R.hg) (Nat.cast_nonneg _)
  · rw [Nat.cast_mul,Nat.cast_pow]
    exact (mul_le_mul ok.tape (pow_le_pow_right₀ positive (by decide : 2 ≤ 6))
      (by positivity) R.hs).trans (le_mul_of_one_le_left
        (mul_nonneg R.hs (by positivity)) live)

theorem RatesFit.leaf (ok : RatesFit K R) (x y N : ℕ) :
    leafFactor x y N * (gateFactor K : ℝ) ≤ R.gates := by
  have large : (1 : ℝ) ≤ M := by exact_mod_cast (by decide : 1 ≤ M)
  refine (mul_le_mul_of_nonneg_right ?_ (Nat.cast_nonneg _)).trans ok.gate
  unfold leafFactor
  split <;> first | exact large | exact le_rfl

end Fourier.Staircase.Bisection
