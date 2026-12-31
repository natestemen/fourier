import Fourier.StaircaseActiveModePrice

/-!
# Price of the column and row recovery formulas
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

variable {α : Type} {m u n k : ℕ} {a : Plan} {X : Input α}
    {R S M : α → YoungDiagram} {v : α → Fin k → ℕ} {bits : α → Bits k}
    {q : α → Fin n → ℕ}

namespace Dictionary

variable (T : Dictionary X v bits)
    (H : Room X m) (U : Axes X m R) (V : Axes X m S) (fit : ∀ x, (M x).card ≤ m)
    (valley : ∀ x i, (M x).rowLen i = (R x).rowLen i -
      (if (S x).rowLen i < (R x).rowLen i then 1 else amount (v x) (bits x) (i+2)))
    (peak : ∀ x i, (M x).rowLen i = (S x).rowLen i +
      (if (S x).rowLen i < (R x).rowLen i then 1 else amount (v x) (bits x) (i+1)))
    (Q : X.Has q) (small : ∀ x i, q x i ≤ m)

def weight := U.rows.price + U.cols.price + V.rows.price + V.cols.price +
  T.keys.price + T.mask.price + 23

theorem before_price :
    (T.before H U V fit valley Q small).price = T.weight U V + 7*Q.price := by
  change (U.query H Q).price + ((V.query H Q).price +
    ((T.keys.price + (T.mask.price + (Q.price + (1+(1+(1+1))) + 1)) + 1) + (1+1))) + 1 = _
  rw [query_price,query_price,weight]
  omega

theorem after_price :
    (T.after H U V fit peak Q small).price = T.weight U V + 7*Q.price := by
  change (U.query H Q).price + ((V.query H Q).price +
    ((T.keys.price + (T.mask.price + (Q.price + (1+(1+(1+1))) + 1)) + 1) + (1+1))) + 1 = _
  rw [query_price,query_price,weight]
  omega

theorem valley_rows_price (horizontal : ∀ x, Horizontal (M x) (S x)) :
    (T.valleyAxes H U V fit valley horizontal).rows.price = T.weight U V + 7 :=
  T.before_price H U V fit valley H.indices (fun _ i => i.isLt.le.trans H.upper)

theorem valley_cols_price (horizontal : ∀ x, Horizontal (M x) (S x)) :
    (T.valleyAxes H U V fit valley horizontal).cols.price =
      T.weight U V + 8*V.cols.price + 39 := by
  let C := T.before H U V fit valley V.cols.pred (fun x i =>
    (Nat.sub_le _ _).trans ((col_bound _ _).trans (V.fit x)))
  change V.cols.price + (C.price+(1+(1+1)))+1 = _
  unfold C
  rw [before_price,pred_price]
  omega

theorem peak_rows_price (horizontal : ∀ x, Horizontal (R x) (M x)) :
    (T.peakAxes H U V fit peak horizontal).rows.price = T.weight U V + 7 :=
  T.after_price H U V fit peak H.indices (fun _ i => i.isLt.le.trans H.upper)

theorem peak_cols_price (horizontal : ∀ x, Horizontal (R x) (M x)) :
    (T.peakAxes H U V fit peak horizontal).cols.price =
      T.weight U V + 8*U.cols.price + 4 := by
  let C := T.after H U V fit peak U.cols (fun x i => (col_bound _ _).trans (U.fit x))
  change U.cols.price + (C.price+(1+(1+1)))+1 = _
  unfold C
  rw [after_price]
  omega

theorem star_price (hit : α → Bool) (e : ∀ z, amount (v z) (bits z) 1 = (hit z).toNat) :
    (T.star H hit e).price = T.keys.price+(T.mask.price+1)+1 := rfl

end Dictionary

theorem recover_price (H : Room X m) (σ : α → Strip.Orientation)
    (sel : ∃ j, ∀ z, X.data z j = Port.vertical (σ z))
    (A : Axes X m (fun z => orient (σ z) (M z))) (hit : α → Bool)
    (b : X.Emits (fun z (_ : Fin 1) => hit z)) :
    ((Axes.recover (D := M) H σ sel A).field H (f := hit) b).price =
      b.price + 2*(A.rows.price+A.cols.price)+9 := by
  change b.price + ((1+(A.rows.price+(A.cols.price+(1+1)))+1 +
    (1+(A.rows.price+(A.cols.price+(1+1)))+1)) + 1) = _
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
