import Fourier.StaircaseCauchyCompactBands

/-!
# Matching both gather tables and the raw mass array

The dynamic offset is exactly the end of the first live prefix.
The proof covers the missing ordinary column at cardinality one
and all unused addresses in both banks.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)
variable {I : Type} [Fintype I] [LinearOrder I]
    (same : Fintype.card I = Fintype.card X) (right : Bool)
    (src : I ↪ Bits ((guarded a).d+1))
    (h : ∀ i, Form.eval (input S) ∘ label a right (rank i) = src i)

include h in
theorem rank_array (fit : Fintype.card I + Fintype.card I ≤ Deck.slots a) :
    rankData (input S) right =
    Deck.array (Star.pair S.cap same right src) (Deck.positions fit) := by
  funext diff
  apply two_bands fit
  · intro i
    rw [Deck.array,(Deck.positions fit).injective.extend_apply]
    funext b
    rw [rank_read,left_pos,merge_low _ ((rank_below i).trans_eq same)]
    exact congrFun (rank_at S same right src h false diff i) b
  · intro i
    rw [Deck.array,(Deck.positions fit).injective.extend_apply]
    funext b
    rw [rank_read,right_pos,same,merge_high]
    · exact congrFun (rank_at S same right src h true diff i) b
    · exact congrFun (rank_off S false right diff (Nat.le_add_right _ _)) b
  · intro i pad
    rw [Deck.array,Function.extend_apply' _ _ _ (unused fit pad)]
    funext b
    rw [rank_read]
    apply merge_off
    · exact congrFun (rank_off S false right diff (by omega)) b
    · exact congrFun (rank_off S true right diff (by omega)) b

theorem mass_array : massData (input S) =
    Raw.entries (Star.guardedData S) (Deck.massOrder S) := by
  apply two_bands (Deck.mass_room S)
  · intro i
    rw [Deck.massOrder,Raw.entries,Raw.point_active,Raw.charge_active]
    funext b
    rw [mass_read,left_pos,merge_low _ (rank_below i)]
    exact congrFun (mass_row S i) b
  · intro i
    rw [Deck.massOrder,Raw.entries,Raw.point_active,Raw.charge_active]
    funext b
    rw [mass_read,right_pos,merge_high]
    · exact congrFun (mass_col S i) b
    · exact congrFun (row_off S (Nat.le_add_right _ _)) b
  · intro i pad
    have u : ¬ ∃ t, Deck.massOrder S t = i := unused (Deck.mass_room S) pad
    rw [Raw.entries,Raw.points,Raw.charges,Function.extend_apply' _ _ _ u,
      Function.extend_apply' _ _ _ u,raw_zero]
    funext b
    rw [mass_read]
    apply merge_off
    · exact congrFun (row_off S (by omega)) b
    · exact congrFun (col_off S (by omega)) b

variable [LinearOrder (Option Y)] (t : Terminal Y)

include t in
theorem records : rankData (input S) = Deck.records S := by
  funext s
  cases s
  · exact rank_array S (I := X) rfl false (Star.guardedData S).rowLabel
      (label_row S) (Deck.rank_room S)
  · exact rank_array S (Star.same S) true (Star.guardedData S).colLabel
      (label_column S t) (by rw [Star.same S]; exact Deck.rank_room S)

end Compact
end Fourier.Staircase.Cauchy
