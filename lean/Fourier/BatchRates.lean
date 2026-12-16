import Fourier.BatchSampler
import Fourier.BatchPrecision

/-!
# Cost of actual shared rotation layers

Each lane has its own synthesized increments. The Boolean sort is
charged once per direction per batch, and all lane arithmetic reuses
one scratch area. The sampler traverses d+1 levels.
-/

namespace Fourier.Exterior.Batch.Ratio
open FiniteExterior CliffordT CliffordT.Synthesis CliffordT.Boolean.Arithmetic.Cordic
    Fmm Fmm.LaunchCost
variable (a : Plan) (K : Routine) {j m c k : ℕ}

theorem arithmetic (small : j ≤ 200*a.D) :
    1+2100*(j+a.b+1)^2 ≤ 10^8*a.D^2 := by
  have b : j+a.b+1 ≤ 218*a.D := by have := a.b_bound; have := a.size_pos; omega
  have z := Nat.pow_le_pow_left b 2
  have t := Nat.one_le_pow 2 _ a.size_pos
  linarith only [z,t]

theorem scratch (small : j ≤ 200*a.D) : work a j ≤ 10^8*a.D^2 :=
  (tape_bound 1 _ _).trans (arithmetic a small)

theorem rotations (small : j ≤ 200*a.D) :
    price a K j ≤ 10^10*(K.factor+1)*a.D^5 := by
  have z : a.b+1 ≤ 18*a.D := by have := a.b_bound; have := a.size_pos; omega
  have inc := K.increment_price a.s
  have bound := Nat.mul_le_mul_left K.factor
    (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (Nat.pow_le_pow_left a.s_bound 4)) 2)
  have t := Nat.mul_le_mul z (inc.trans bound)
  have q := Nat.pow_le_pow_right a.size_pos (by decide : 2 ≤ 5)
  have f := Nat.mul_le_mul_left K.factor (Nat.pow_le_pow_right a.size_pos (by decide : 1 ≤ 5))
  rw [pow_one] at f
  unfold price
  linarith only [arithmetic a small,t,q,f,Nat.zero_le (K.factor*a.D^5),Nat.zero_le (a.D^5)]

variable {T : Type} {n : ℕ} (A : Rect.Layer m c k (h a) a.d a.R (g a))
    (E : Rect.LaneMap T n m k) (r : Rect.Route n a.d (g a))

theorem sampler (hc : c ≤ 720*a.K*a.D) (hk : k ≤ 2^h a) :
    (A.sampler a K E r).length ≤ 10^11*(K.factor+1)*a.K*a.D^6 ∧
    Rect.Layer.wires a m c k (h a) (g a) ≤ m+10^9*a.K*a.D^4 := by
  have width : a.R ≤ 200*a.D := by have := a.record_bound; omega
  have step (i : Fin (a.d+1)) :
      (A.turn a K E r i).length ≤ 10^11*(K.factor+1)*a.K*a.D^5 := by
    apply (layer_price a K (A.loader i) (Function.Embedding.refl _)
      (show a.R ≤ 2*a.R by omega) (E.wire (r.partner i))).trans
    have s := Nat.mul_le_mul (discount hk) (rotations a K width)
    linarith only [s,(tree A hc hk i).2,grow a 4 5 (by decide),Nat.zero_le (K.factor*a.K*a.D^5),
      Nat.zero_le (a.K*a.D^5)]
  constructor
  · have e := flatten_price _ step (List.finRange (a.d+1))
    rw [List.length_finRange] at e
    exact e.trans ((Nat.mul_le_mul_right _ a.depth).trans_eq (by ring))
  · have z := (tree A hc hk ⟨0,by omega⟩).1
    have t : 1 ≤ a.D^2 := Nat.one_le_pow _ _ a.size_pos
    have e : a.D^2 ≤ a.K*a.D^2 := Nat.le_mul_of_pos_left _ a.positive
    unfold Rect.Layer.wires Rect.Layer.room Rect.Layer.bits
    linarith only [z,t,e,grow a 2 4 (by decide),scratch a width]

end Fourier.Exterior.Batch.Ratio
