import Fourier.StaircaseBisectPrepare

/-!
# Local prices including generation of all control bits

The outer action keeps one Boolean history throughout all bisections.
The descendants have the same scratch bound as before. Neither the
input nor a control table is copied at intermediate tableau images.
-/

noncomputable section
namespace Fourier.Staircase.Bisection.Controls
open CliffordT Young Switch.Bank Synthesis

variable {ι : Type} {m p r b n a N C : ℕ} {X : ι → Bits r}
    {g : ι → GroupN b} {fit : a+b ≤ N} {R : Rates} {K : Routine}

def inside : Tree r N → Tree r N
  | .frame _ t => t
  | t => t

abbrev core (ref : ℕ → Fin r) (fit : a+b ≤ N) := inside (actionTree ref fit)
abbrev call (b N : ℕ) : Call := ⟨.perm,b,N⟩

theorem action_frame (ref : ℕ → Fin r) (fit : a+b ≤ N) (hb : 1 ≤ b) :
    actionTree ref fit = .frame (call b N) (core ref fit) := by
  unfold core actionTree
  rw [Benes.actionAt,dif_neg (by omega),plan]
  rfl

theorem core_legal (ref : ℕ → Fin r) (fit : a+b ≤ N) (hb : 1 ≤ b) :
    Check (call b N) (core ref fit) ∧ (core ref fit).Legal := by
  have h := (action_legal ref fit hb).1
  rw [action_frame ref fit hb] at h
  exact h

def allowance (C : ℕ) := 2+14*C

structure Prices (K : Routine) (C : ℕ) (R : Rates) : Prop extends RatesFit K R where
  gates : ((30*allowance C + M*gateFactor K : ℕ) : ℝ) ≤ R.gates
  storage : ((allowance C + spaceFactor : ℕ) : ℝ) ≤ R.space

def Sized (S : Source X g fit) (C m : ℕ) : Prop :=
  S.file.size ≤ 2+14*C*b*(sizeBits m)^5

theorem forWidth (lib : Primitives C) (hb : 1 ≤ b) (hw : b ≤ m)
    (fit : a+b ≤ N) (input : Input X g (sizeBits m)) :
    ∃ S : Source X g fit, Sized S C m := by
  have large : b+1 ≤ 2^sizeBits m :=
    (Nat.add_le_add_right hw 1).trans ((Layout.ceilLog_cover (m+1)).trans
      (Nat.pow_le_pow_right (by decide) (by unfold sizeBits; omega)))
  exact source lib fit (by unfold sizeBits; omega) hb large input

namespace Source
variable (S : Source X g fit)

abbrev gates (K : Routine) (n m p : ℕ) :=
  (S.Word n m p).length + ((core S.ref fit).localWord K n m p).length + (S.Word n m p).length

theorem price (ok : Prices K C R) (ambient : n ≤ 2*m) (hb : 1 ≤ b) (h : Sized S C m)
    {ticks : ℕ} (time : Timely R m p (call b N) ticks) :
    LocalCost R m p (call b N) (S.gates K n m p) ticks (S.file.size+tapeSize n m p) := by
  let D := sizeBits m+p
  have d : 2 ≤ D := by unfold D sizeBits; omega
  have sizeBound : S.file.size ≤ allowance C*b*D^5 := by
    have up : 14*C*b*(sizeBits m)^5 ≤ 14*C*b*D^5 :=
      Nat.mul_le_mul_left _ (Nat.pow_le_pow_left (by unfold D; omega) _)
    have pos : 1 ≤ b*D^5 := Nat.one_le_iff_ne_zero.mpr (by positivity)
    rw [allowance,Nat.add_mul,Nat.add_mul]
    unfold Sized at h
    linarith only [h,up,pos]
  have check := (core_legal S.ref fit hb).1
  have links : (core S.ref fit).localCount ≤ b*M := check.count
  have gate : S.gates K n m p ≤ b*((30*allowance C+M*gateFactor K)*D^5) := by
    have bank := ((core S.ref fit).local_length (p := p) K ambient).trans
      (Nat.mul_le_mul_right _ links)
    have prep := (load_price S.file.tape n (precision m p) N).trans
      (Nat.mul_le_mul_left _ sizeBound)
    unfold gates Word D at *
    linarith only [bank,prep]
  have scratch : tapeSize n m p ≤ spaceFactor*D^2 := by
    have u : sizeBits m + precision m p ≤ (2+11)*D := localBits_le le_rfl
    have w := coordinate_width ambient
    have bound : sizeBits n + precision m p + 4 ≤ 16*D := by omega
    rw [spaceFactor,Nat.mul_assoc,← Nat.mul_pow]
    exact (Switch.Pair.scratch_bound _ _).trans
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_left bound 2))
  have space : S.file.size + tapeSize n m p ≤ b*((allowance C+spaceFactor)*D^5) := by
    have pad : spaceFactor*D^2 ≤ b*(spaceFactor*D^5) :=
      (Nat.mul_le_mul_left _ (Nat.pow_le_pow_right (by omega) (by decide : 2 ≤ 5))).trans
        (Nat.le_mul_of_pos_left _ hb)
    linarith only [pad,sizeBound,scratch]
  have pos : 1 ≤ (D : ℝ) := by exact_mod_cast (by omega : 1 ≤ D)
  refine ⟨(Nat.cast_le.mpr gate).trans ?_,time,(Nat.cast_le.mpr space).trans ?_⟩
  · rw [Nat.cast_mul,Nat.cast_mul,Nat.cast_pow]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul ok.gates (pow_le_pow_right₀ pos (by decide : 5 ≤ 7))
        (by positivity) R.hg) (Nat.cast_nonneg _)
  · rw [Nat.cast_mul,Nat.cast_mul,Nat.cast_pow]
    exact mul_le_mul_of_nonneg_left
      (mul_le_mul ok.storage (pow_le_pow_right₀ pos (by decide : 5 ≤ 6))
        (by positivity) R.hs) (Nat.cast_nonneg _)

end Source
end Fourier.Staircase.Bisection.Controls
