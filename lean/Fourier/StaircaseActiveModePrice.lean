import Fourier.StaircaseActivePrice

/-!
# Charging the free keys and the two occupancy comparisons
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

variable {α : Type} {m u n k : ℕ} {a : Plan} {X : Input α}
    {R S M : α → YoungDiagram} {A : α → Fin n → Runs.Run}
    (H : Room X m) (U : Axes X m R) (V : Axes X m S) (Y : Axes X m M)
    {q : α → Fin k → ℕ} (Q : X.Has q)

theorem eligibleIn_price :
    (eligibleIn H U V Q).price =
      U.rows.price + U.cols.price + 2*(V.rows.price + V.cols.price) + 10*Q.price + 98 := by
  change Q.price + ((V.query H Q.pred).price + ((U.query H Q.pred.pred).price +
    ((V.query H Q.pred.pred).price + 1))) + 1 = _
  simp only [query_price,pred_price]
  omega

theorem eligibleOut_price :
    (eligibleOut H U V Q).price =
      2*(U.rows.price + U.cols.price) + V.rows.price + V.cols.price + 10*Q.price + 83 := by
  change Q.price + ((V.query H Q.pred).price + ((U.query H Q.pred.pred).price +
    ((U.query H Q.pred).price + 1))) + 1 = _
  simp only [query_price,pred_price]
  omega

theorem encodeIn_price (hit : α → Bool) (get : ∃ j, ∀ z, X.data z j = hit z) :
    (encodeIn H U Y Q hit get).price = U.rows.price + U.cols.price +
      Y.rows.price + Y.cols.price + 7*Q.price + 77 := by
  change Q.price + ((Y.query H Q.pred.pred).price + ((U.query H Q.pred.pred).price +
    (1 + 1))) + 1 = _
  simp only [query_price,pred_price]
  omega

theorem encodeOut_price :
    (encodeOut H V Y Q).price = V.rows.price + V.cols.price +
      Y.rows.price + Y.cols.price + 7*Q.price + 47 := by
  change Q.price + ((V.query H Q.pred).price + ((Y.query H Q.pred).price + (1 + 1))) + 1 = _
  simp only [query_price,pred_price]
  omega

namespace Layer.Access
variable {F : Layer α m a} (B : Setup m a u) (h : Access F X)

theorem prior_rows : h.prior.rows.price = 6 := rfl
theorem prior_cols : h.prior.cols.price = 6 := rfl
theorem later_rows : h.later.rows.price = 6 := rfl
theorem later_cols : h.later.cols.price = 6 := rfl

theorem left_price : (h.left B).price = 1255 := by
  let N := fun z => B.normal (F.S z) (F.sBound z)
  let T := h.later.slots h.room N B.slots (h.capacity.symm ▸ B.more)
  change (eligibleIn h.room h.prior h.later T).price+1 = _
  rw [eligibleIn_price]
  have ht : T.price = _ := slot_price h.room h.later N B.slots _
  rw [ht]
  simp only [prior_rows,prior_cols,later_rows,later_cols]

theorem right_price : (h.right B).price = 1240 := by
  let N := fun z => B.normal (F.R z) (F.rBound z)
  let T := h.prior.slots h.room N B.slots (h.capacity.symm ▸ B.more)
  change (eligibleOut h.room h.prior h.later T).price+1 = _
  rw [eligibleOut_price]
  have ht : T.price = _ := slot_price h.room h.prior N B.slots _
  rw [ht]
  simp only [prior_rows,prior_cols,later_rows,later_cols]

theorem lists_price : (h.lists B).price = 3201 := by
  have size : a.K-1 ≤ X.cap := (Nat.le_succ _).trans (by rw [h.capacity];exact B.more)
  let l := h.prior.profile h.room h.width size
    (fun z => B.normal _ (F.rBound z)) (fun z => (B.normal _ (F.rBound z)).describes rfl)
  let r := h.later.profile h.room h.width size
    (fun z => B.normal _ (F.sBound z)) (fun z => (B.normal _ (F.sBound z)).describes rfl)
  change 1+(l.price+r.price) = _
  unfold l r
  rw [profile_price,profile_price]
  simp only [prior_rows,prior_cols,later_rows,later_cols]

end Layer.Access
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
