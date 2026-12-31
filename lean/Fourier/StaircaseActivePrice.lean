import Fourier.StaircaseActiveAccess

/-!
# Charging shared-axis queries and histogram extraction

The estimates count repeated calculations even when a cached result
could be shared. All coefficients are in units of one batch operation.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

variable {α : Type} {m u n k : ℕ} {a : Plan} {X : Input α}
    {D : α → YoungDiagram} {A : α → Fin n → Runs.Run}
    (H : Room X m) (U : Axes X m D) {q : α → Fin k → ℕ} (Q : X.Has q)

theorem pred_price : Q.pred.price = Q.price + 5 := by
  change Q.price + (1+(1+(1+1)))+1 = _
  omega

theorem query_price :
    (U.query H Q).price = U.rows.price + U.cols.price + 3*Q.price + 7 := by
  change Q.price + (1 + ((1 + (U.rows.price + Q.price) + 1) +
    ((U.cols.price + (1+Q.price) + 1) + 1))) + 1 = _
  omega

variable (normal : ∀ z, Runs.Move.Normal (D z) (A z)) (room : n ≤ X.cap)

theorem drops_price : (U.drops H).price = 2*U.rows.price + 9*U.cols.price + 39 := by
  let C := U.candidate H
  change C.price + ((U.query H C.pred).price + ((U.query H C).price + (1+1))) + 1 = _
  rw [query_price,query_price,pred_price]
  have c : C.price = U.cols.price + 1 := rfl
  omega

theorem height_price :
    (U.heights H normal room).price = 2*U.rows.price + 9*U.cols.price + 40 := by
  change (U.drops H).price + 1 = _
  rw [drops_price]

theorem width_price :
    (U.widths H normal room).price = 14*U.rows.price + 56*U.cols.price + 273 := by
  let C := U.heights H normal room
  change (U.query H C.pred).price + ((U.query H C).price + (1+(1+1))) + 1 = _
  rw [query_price,query_price,pred_price]
  have c : C.price = _ := height_price H U normal room
  omega

theorem slot_price (pos : 0 < n) (more : n+1 ≤ X.cap) :
    (U.slots H normal pos more).price = 2*U.rows.price + 9*U.cols.price + 46 := by
  let C := U.heights H normal ((Nat.le_succ _).trans more)
  change C.price + (1+(1+(1+1))) + 1 + 1 = _
  have c : C.price = _ := height_price H U normal _
  omega

variable {B : α → Runs.ListAt a} (width : X.width = a.d) (fits : a.K-1 ≤ X.cap)
    (canon : ∀ z, Runs.Move.Normal (D z) (B z)) (desc : ∀ z, Runs.Describes a (D z) (B z))

theorem profile_price :
    (U.profile H width fits canon desc).price = 32*U.rows.price + 130*U.cols.price + 628 := by
  let l := U.heights H canon fits
  let r := U.widths H canon fits
  change (l.price+r.price+1)+(l.price+r.price)+1 = _
  have x : l.price = _ := height_price H U canon _
  have y : r.price = _ := width_price H U canon _
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
