import Fourier.StaircaseCauchyBarrel
import Fourier.StaircaseCauchyOrder

/-!
# Decoding the compact geometry

A pair of presence bits determines the distinguished star. Its
coordinate bits are zero and its star tag is one. The two rank
orders can differ from coordinate order, since the moment circuit
will sort the raw charges itself.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
abbrev Cell (a : Plan) := Form (Fin (bits a))
open Form

def get (a : Plan) (right : Bool) (j : ℕ) (i : Fin (a.d+1)) : Cell a :=
  if h : j < a.K then .pin (position a right ⟨j,h⟩ i) else .lit false

def active (a : Plan) (right : Bool) (j : ℕ) := get a right j (Fin.last a.d)
def label (a : Plan) (right : Bool) (j : ℕ) : Fin (a.d+1) → Cell a :=
  Fin.snoc (α := fun _ => Cell a) (get a right j ∘ Fin.castSucc)
    (if right then plus (active a false j) (active a true j) else .lit false)

theorem get_price (a : Plan) (right : Bool) (j : ℕ) (i : Fin (a.d+1)) :
    (get a right j i).gates = 0 := by rw [get]; split <;> rfl

theorem active_price (a : Plan) (right : Bool) (j : ℕ) :
    (active a right j).gates = 0 := get_price _ _ _ _

theorem label_price (a : Plan) (right : Bool) (j : ℕ) (i : Fin (a.d+1)) :
    (label a right j i).gates ≤ 1 := by
  cases i using Fin.lastCases with
  | cast i => simp [label,get_price]
  | last => cases right <;> simp [label,plus,gates,active_price]

theorem binary_zero (d : ℕ) : Digit.binary d 0 = fun _ => false := by
  induction d with
  | zero => funext i; exact Fin.elim0 i
  | succ d ih =>
    funext i
    cases i using Fin.cases <;> simp [Digit.binary,ih]

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

theorem get_read (right : Bool) (j : ℕ) : Form.eval (input S) ∘ get a right j = table S right j := by
  funext i
  by_cases h : j < a.K
  · simp [get,h,read]
  · simp [padding S right (le_of_not_gt h),get,h]

theorem living (j : ℕ) : (active a false j).eval (input S) = decide (j < Fintype.card X) :=
  (congrFun (get_read S false j) _).trans (present a.d S.x j)

theorem ordinary (j : ℕ) : (active a true j).eval (input S) = decide (j < Fintype.card Y) :=
  (congrFun (get_read S true j) _).trans (present a.d S.y j)

theorem label_row (x : X) :
    Form.eval (input S) ∘ label a false (rank x) = (Star.guardedData S).rowLabel x := by
  have h : Form.eval (input S) ∘ get a false (rank x) = Rect.code a.d (S.x x) true :=
    (get_read S _ _).trans (line_at a.d S.x x)
  change _ = Rect.code a.d (S.x x) false
  funext i
  cases i using Fin.lastCases with
  | cast i => simpa [label,Rect.code] using congrFun h i.castSucc
  | last => simp [label,Rect.code]

variable [LinearOrder (Option Y)] (t : Terminal Y)

include t in
theorem label_column (j : Option Y) :
    Form.eval (input S) ∘ label a true (rank j) = (Star.guardedData S).colLabel j := by
  have c := S.card
  cases j with
  | some j =>
    rw [t.ordinary]
    have y := rank_below j
    have x : rank j < Fintype.card X := by omega
    have h : Form.eval (input S) ∘ get a true (rank j) = Rect.code a.d (S.y j) true :=
      (get_read S _ _).trans (line_at a.d S.y j)
    change _ = Rect.code a.d (S.y j) false
    funext i
    cases i using Fin.lastCases with
    | cast i => simpa [label,Rect.code] using congrFun h i.castSucc
    | last => simp [label,Rect.code,living,ordinary,x,y]
  | none =>
    rw [t.last]
    have x : Fintype.card Y < Fintype.card X := by omega
    have h : Form.eval (input S) ∘ get a true (Fintype.card Y) = fun _ => false :=
      (get_read S _ _).trans (line_off a.d S.y le_rfl)
    change _ = Rect.code a.d 0 true
    funext i
    cases i using Fin.lastCases with
    | cast i => simpa [label,Rect.code,binary_zero] using congrFun h i.castSucc
    | last => simp [label,Rect.code,living,ordinary,x]

end Compact
end Fourier.Staircase.Cauchy
