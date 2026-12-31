import Fourier.StaircaseCauchyIdle
import Fourier.StaircaseCauchyColumns

/-!
# Using the existing antisymmetric register

For K = 2^h the two low bands are the dummies and the original ranks.
The execution bit is h+1. All five flags, both (d+1)-bit coordinates
and the descriptor fit in the existing word, without a new lane bank.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded Both Lane number payload)
open CliffordT.Antisym Exterior.Padding
namespace Address

def offset (a : Plan) : Index a → ℕ
  | .inl i => 5+i.val
  | .inr (.inl j) => 5+g a+j.val
  | .inr (.inr (.inl j)) => 5+g a+(a.d+1)+j.val
  | .inr (.inr (.inr i)) => i.val

theorem offset_inj (a : Plan) : Function.Injective (offset a) := by
  rintro (i|i|i|i) (j|j|j|j) <;> simp [offset,Fin.ext_iff] <;> omega

variable (a : Plan) {t : ℕ} (cap : t ≤ a.K)

theorem fits (x : Index (guarded a)) : a.height+1+offset (guarded a) x < Antisym.bits a := by
  have h := levels a.round (show 2^a.height ≤ a.round.K from le_rfl)
  have hj : g (guarded a) ≤ a.d+2 := by
    apply Layout.ceilLog_le_iff.mpr
    change 4*a.d+4 ≤ 2^(a.d+2)
    rw [pow_add]
    have := Nat.lt_two_pow_self (n := a.d)
    omega
  have d : a.d+2+a.round.f ≤ a.round.D := by
    change a.d+2+width a.round.K ≤ 2+a.d+width a.round.K+a.r
    omega
  have eg : (guarded a).d = a.d := rfl
  unfold Antisym.bits seedBits
  rcases x with i|i|i|i <;> simp only [offset] <;> omega

def wires : Wires (guarded a) (Antisym.bits a) where
  toFun i := ⟨a.height+1+offset (guarded a) i,fits a i⟩
  inj' _ _ e := offset_inj _ (Nat.add_left_cancel (congrArg Fin.val e))

theorem lo (i : Index (guarded a)) : a.height+1 ≤ (wires a i).val :=
  Nat.le_add_right _ _

theorem low_only (j : Fin (Antisym.bits a)) (hj : j.val < a.height+2) :
    (wires a).ReadOnly j := by
  rintro i rfl
  exact Fin.ext (by
    change _ = a.height+1+0
    have := lo a i
    omega)

def raw : Both a t ↪ Bits (Antisym.bits a) where
  toFun x := Digit.binary (Antisym.bits a) (number a x)
  inj' := by
    intro i j h
    apply Particle.Tagged.number_inj a cap
    rw [← Digit.binary_value _ _ (Particle.Tagged.number_lt a cap i),
      ← Digit.binary_value _ _ (Particle.Tagged.number_lt a cap j)]
    exact congrArg Boolean.Compare.value h

def live : Lane a t ↪ Bits (Antisym.bits a) := ⟨fun x => raw a cap (real _ x),
  fun _ _ h => Sum.inr.inj (toLex.injective ((raw a cap).injective h))⟩

def dummy (i : Fin (2^a.height)) := raw a cap (toLex (.inl i))

def rank {I : Type} [Fintype I] [LinearOrder I] (same : Fintype.card I = t) :=
  (Particle.Tagged.source a same).trans (live a cap)

theorem idle (x : Both a t) (n : number a x < 2^(a.height+1)) :
    (wires a).Idle (raw a cap x) := by
  have clear (i : Fin 5) : raw a cap x ((wires a).status i) = false := by
    let u := (wires a).status i
    have e : a.height+1 ≤ u.val := lo a _
    have lt : number a x < 2^u.val :=
      n.trans_le (Nat.pow_le_pow_right (by decide) e)
    change Digit.binary (Antisym.bits a) (number a x) ⟨u.val,u.isLt⟩ = false
    rw [Particle.Tagged.digit_at,Nat.div_eq_of_lt lt]
    decide
  exact ⟨clear 0,clear 1,clear 4⟩

theorem dummy_idle (i : Fin (2^a.height)) : (wires a).Idle (dummy a cap i) :=
  idle a cap _ (by change i.val < _; rw [pow_succ]; omega)

theorem rank_idle {I : Type} [Fintype I] [LinearOrder I] (same : Fintype.card I = t) (i : I) :
    (wires a).Idle (rank a cap same i) := by
  apply idle a cap
  change 2^a.height+(Particle.Tagged.indices same i).val < _
  have : t ≤ 2^a.height := cap.trans a.covered
  rw [pow_succ]
  omega

theorem rank_tag {I : Type} [Fintype I] [LinearOrder I] (same : Fintype.card I = t) (i : I) :
    rank a cap same i (wires a).run = false := (rank_idle a cap same i).run

end Address
end Fourier.Staircase.Cauchy
