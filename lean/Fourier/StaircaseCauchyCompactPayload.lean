import Fourier.StaircaseCauchyCompactLabels

/-!
# Keys and XOR differences for rank exchange

The seed key has the exact lane layout used by the launch.
All data bits are read directly from the compact geometry. The
rank key at an array location is a public bit pattern. Both ends
of its transposition store the XOR difference.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open Form

def payload (a : Plan) (right : Bool) (j : ℕ) : Index (guarded a) → Cell a
  | .inl _ => .lit false
  | .inr (.inl i) => if right then .lit false else label a right j i
  | .inr (.inr (.inl i)) => if right then label a right j i else .lit false
  | .inr (.inr (.inr i)) => .lit (![true,false,!right,false,false] i)

def source (a : Plan) (right : Bool) (j : ℕ) : Fin (Antisym.bits a) → Cell a :=
  Function.extend (Address.wires a) (payload a right j) (fun _ => .lit false)

def key (a : Plan) (high right : Bool) (j : ℕ) (b : Fin (Antisym.bits a)) : Cell a :=
  if high then source a right j b else .lit (Digit.binary _ (2^a.height+j) b)

def rankField (a : Plan) (high right diff : Bool) (j : ℕ) (b : Fin (Antisym.bits a)) : Cell a :=
  both (active a false j)
    (if diff then plus (key a high right j b) (key a (!high) right j b)
      else key a high right j b)

theorem payload_cost (a : Plan) (right : Bool) (j : ℕ) (i : Index (guarded a)) :
    (payload a right j i).gates ≤ 1 := by
  rcases i with i|i|i|i <;> cases right <;>
    first | exact Nat.zero_le _ | exact label_price a false j i | exact label_price a true j i

theorem source_cost (a : Plan) (right : Bool) (j : ℕ) (b : Fin (Antisym.bits a)) :
    (source a right j b).gates ≤ 1 := by
  by_cases h : ∃ i, Address.wires a i = b
  · obtain ⟨i,rfl⟩ := h
    rw [source,(Address.wires a).injective.extend_apply]
    exact payload_cost _ _ _ _
  · rw [source,Function.extend_apply' _ _ _ h]; exact Nat.zero_le _

theorem key_cost (a : Plan) (high right : Bool) (j : ℕ) (b : Fin (Antisym.bits a)) :
    (key a high right j b).gates ≤ 1 := by
  cases high
  · exact Nat.zero_le _
  · exact source_cost _ _ _ _

theorem rankField_cost (a : Plan) (high right diff : Bool) (j : ℕ)
    (b : Fin (Antisym.bits a)) : (rankField a high right diff j b).gates ≤ 4 := by
  have := key_cost a high right j b
  have := key_cost a (!high) right j b
  cases diff <;> simp only [rankField,Bool.false_eq_true,if_false,if_true,
    both,plus,gates,active_price] <;> omega

variable {a : Plan} (right : Bool) (j : ℕ) (x : Bits (bits a)) (s : Bits (a.d+1))
    (h : Form.eval x ∘ label a right j = s)

include h in
theorem payload_read (i : Index (guarded a)) :
    (payload a right j i).eval x =
      Wires.field (Wires.seed (guarded a) right s (fun _ => false) false) i := by
  rcases i with i|i|i|i
  · rfl
  · cases right
    · exact congrFun h i
    · rfl
  · cases right
    · rfl
    · exact congrFun h i
  · cases right <;> fin_cases i <;> rfl

include h in
theorem source_read : Form.eval x ∘ source a right j =
    (Address.wires a).pack (Wires.seed (guarded a) right s (fun _ => false) false) := by
  funext b
  by_cases e : ∃ i, Address.wires a i = b
  · obtain ⟨i,rfl⟩ := e
    rw [Function.comp_apply,source,(Address.wires a).injective.extend_apply,Wires.read]
    exact payload_read right j x s h i
  · rw [Function.comp_apply,source,Function.extend_apply' _ _ _ e,Wires.outside _ _ _ e]
    rfl

end Compact
end Fourier.Staircase.Cauchy
