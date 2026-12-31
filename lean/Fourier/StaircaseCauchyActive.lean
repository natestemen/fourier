import Fourier.StaircaseCauchyAddress

/-!
# Range of the complete payload band

Every word with the designated execution tag and low bits zero is
present. In particular noncanonical labels produced by rounded digits
still lie in the signal bank.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded Both Lane number payload)
open CliffordT.Antisym Exterior.Padding
namespace Address
def high (a : Plan) (i : Fin (payload a)) : Fin (Antisym.bits a) :=
  ⟨a.height+2+i.val,by
    have := i.isLt
    unfold payload at this
    omega⟩

variable (a : Plan) {t : ℕ} (cap : t ≤ a.K)
abbrev Word (a : Plan) := Bits (Antisym.bits a)

def Occupied (x : Word a) := ∀ i : Fin (Antisym.bits a), i.val < a.height+2 →
  x i = decide (i.val = a.height+1)

theorem occupied_live (v : Fin (2^payload a)) :
    Occupied a (live a cap (toLex (.inr v))) := by
  rintro ⟨i,hi⟩ hi'
  change i < a.height+2 at hi'
  change Digit.binary (Antisym.bits a) ((2*v.val+1)*2^(a.height+1)) ⟨i,hi⟩ =
    decide (i = a.height+1)
  rw [Particle.Tagged.digit_at]
  by_cases h : i = a.height+1
  · rw [h,Nat.mul_div_left _ (Nat.two_pow_pos _)]
    simp
  · have pow : 2^(a.height+1) = 2^(a.height-i)*2*2^i := by
      rw [← pow_succ,← pow_add,show a.height-i+1+i = a.height+1 by omega]
    rw [pow,← mul_assoc,Nat.mul_div_left _ (Nat.two_pow_pos _),← mul_assoc]
    simp [h]

theorem high_ext {x y : Word a} (hx : Occupied a x) (hy : Occupied a y)
    (h : x ∘ high a = y ∘ high a) : x = y := by
  funext j
  by_cases h' : j.val < a.height+2
  · rw [hx _ h',hy _ h']
  · have hj : j.val-(a.height+2) < payload a := by unfold payload; omega
    have e : j = high a ⟨_,hj⟩ := Fin.ext (by simp [high]; omega)
    rw [e]
    exact congrFun h ⟨_,hj⟩

theorem occupied_onto {x : Word a} (hx : Occupied a x) :
    ∃ i : Fin (2^payload a), live a cap (toLex (.inr i)) = x := by
  let f : Fin (2^payload a) → Bits (payload a) := fun i =>
    live a cap (toLex (.inr i)) ∘ high a
  have inj : Function.Injective f := by
    intro i j e
    have eq := high_ext a (occupied_live a cap i) (occupied_live a cap j) e
    exact Sum.inr.inj (toLex.injective ((live a cap).injective eq))
  have bij : Function.Bijective f := by
    rw [Fintype.bijective_iff_injective_and_card]
    exact ⟨inj,by simp only [Bits,Fintype.card_fin,Fintype.card_fun,Fintype.card_bool]⟩
  obtain ⟨i,hi⟩ := bij.2 (x ∘ high a)
  exact ⟨i,high_ext a (occupied_live a cap i) hx hi⟩

theorem packed (x : Payload (guarded a)) : Occupied a ((wires a).pack x) := by
  intro i hi
  by_cases e : i.val = a.height+1
  · have eq : i = (wires a).run := Fin.ext (by change _ = a.height+1+0; omega)
    rw [decide_eq_true e,eq,Wires.rd_run]
  · have off : ¬ ∃ u, wires a u = i := by
      rintro ⟨u,rfl⟩
      have := lo a u
      omega
    rw [Wires.outside _ _ _ off,decide_eq_false e]

variable {a}

theorem drive_live {x y : Word a} {h : ℕ} (right : Bool)
    (R C : Dictionary (h+1) (guarded a).d) (hx : Occupied a x)
    (nz : (wires a).drive right R C y x ≠ 0) : Occupied a y :=
  fun i hi => ((wires a).drive_preserved right R C (low_only a i hi) x y nz).trans (hx _ hi)

theorem H_adjoint_live {x y : Word a} (hx : Occupied a x) (nz : (wires a).Hᴴ y x ≠ 0) :
    Occupied a y :=
  fun i hi => (((wires a).H_preserved (low_only a i hi)).adjoint x y nz).trans (hx _ hi)

end Address
end Fourier.Staircase.Cauchy
