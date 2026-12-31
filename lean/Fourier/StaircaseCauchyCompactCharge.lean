import Fourier.StaircaseCauchyCompactPayload

/-!
# Coordinates and signed charges of ordinary poles

The low band contributes the rows with charge −1. The high band
contributes the ordinary columns with charge +1. Their presence
bits gate the charge, so the implicit star has no mass-table row.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open Form

def charge (high : Bool) : ℤ := if high then 1 else -1

def massField (a : Plan) (high : Bool) (j : ℕ) : Fin (a.d + Shared.span (guarded a)) → Cell a :=
  let b := Shared.span (guarded a)
  let w := Digit.binary b ((charge high % 2^b).toNat)
  Fin.append (get a high j ∘ Fin.castSucc) (fun i => both (active a high j) (.lit (w i)))

theorem massField_cost (a : Plan) (high : Bool) (j : ℕ) (i : Fin (a.d + Shared.span (guarded a))) :
    (massField a high j i).gates ≤ 1 := by
  cases i using Fin.addCases with
  | left i => simp [massField,get_price]
  | right i => simp [massField,both,gates,active_price]

theorem mass_ok {a : Plan} (x : Bits (bits a)) {high : Bool} {j c : ℕ}
    (e : Form.eval x ∘ get a high j = Rect.code a.d c true) :
    Form.eval x ∘ massField a high j = Raw.pack (guarded a) c (charge high) := by
  change _ = Fin.append (Digit.binary a.d c)
    (Digit.binary (Shared.span (guarded a)) (charge high % 2^Shared.span (guarded a)).toNat)
  have h : (active a high j).eval x = true := by
    simpa [active,Rect.code] using congrFun e (Fin.last a.d)
  funext i
  cases i using Fin.addCases with
  | left i =>
    rw [Function.comp_apply,massField]
    simp only [Fin.append_left,Function.comp_apply]
    simpa [Rect.code] using congrFun e i.castSucc
  | right i =>
    simp only [Function.comp_apply,massField,Fin.append_right,eval_both,h,
      Bool.true_and,eval_lit]

theorem mass_off {a : Plan} (x : Bits (bits a)) {high : Bool} {j : ℕ}
    (e : Form.eval x ∘ get a high j = fun _ => false) :
    Form.eval x ∘ massField a high j = fun _ => false := by
  have h : (active a high j).eval x = false := congrFun e (Fin.last a.d)
  funext i
  cases i using Fin.addCases with
  | left i =>
    simp only [Function.comp_apply,massField,Fin.append_left]
    exact congrFun e i.castSucc
  | right i => simp [massField,h]

theorem raw_zero (a : Plan) : Raw.pack a 0 0 = fun _ => false := by
  funext i
  change Fin (a.d + Shared.span a) at i
  cases i using Fin.addCases <;> simp [Raw.pack,binary_zero]

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

theorem mass_row (i : X) : Form.eval (input S) ∘ massField a false (rank i) =
    Raw.pack (guarded a) (S.x i) (-1) :=
  mass_ok _ ((get_read S false _).trans (line_at _ S.x i))

theorem mass_col (i : Y) : Form.eval (input S) ∘ massField a true (rank i) =
    Raw.pack (guarded a) (S.y i) 1 :=
  mass_ok _ ((get_read S true _).trans (line_at _ S.y i))

theorem row_off {j : ℕ} (off : Fintype.card X ≤ j) :
    Form.eval (input S) ∘ massField a false j = fun _ => false :=
  mass_off _ ((get_read S false _).trans (line_off _ S.x off))

theorem col_off {j : ℕ} (off : Fintype.card Y ≤ j) :
    Form.eval (input S) ∘ massField a true j = fun _ => false :=
  mass_off _ ((get_read S true _).trans (line_off _ S.y off))

end Compact
end Fourier.Staircase.Cauchy
