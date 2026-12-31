import Fourier.StaircasePortProfile

/-!
# Testing the parity profile on the physical wires

Row and ordinary column presence identify the star without an
indexed read. A single fixed formula is used for either orientation,
including when the common degree of the active ports is zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Cauchy Cauchy.Compact Cauchy.Compact.Form DiagramWindow Particle

variable (a : FiniteExterior.Plan)

abbrev Expr := Form (Fin (base a))

def live (i : Fin (2^a.height)) : Expr a := .pin (occupiedRef a i)

def cost (out : Bool) (i : Fin (2^a.height)) : Expr a :=
  if h : i.val < a.K then .pin (weightRef a out ⟨i.val,h⟩) else .lit false

def star (i : Fin (2^a.height)) : Expr a :=
  if h : i.val < a.K then
    plus (.pin (flagRef a false ⟨i.val,h⟩)) (.pin (flagRef a true ⟨i.val,h⟩))
  else .lit false

def adjust (out : Bool) : Expr a :=
  if out then .lit false else .pin (verticalRef a)

def test (out : Bool) := formula (live a) (cost a out) (star a) (adjust a out)

theorem test_price (out : Bool) : (test a out).gates ≤ 6*2^a.height + 4 := by
  apply formula_price
  · exact fun _ => rfl
  · intro i
    rw [cost]; split <;> rfl
  · intro i
    rw [star]; split <;> simp [plus,Form.gates]
  · cases out <;> rfl

variable {a} {R S : YoungDiagram} (c : Compatible R S) (v : Bool)
    (w : (window c).Placement a) (x : Bits (2^a.height))

def slot {I : Type} [LinearOrder I] [Fintype I] (fit : Fintype.card I ≤ a.K)
    (i : I) : Fin (2^a.height) := (Antisym.rank i).castLE (fit.trans a.covered)

theorem star_at (i : WithTop (window c).Y) :
    (star a (slot (input_cap c w) i)).eval (flat c v w x) = decide (i = ⊤) := by
  have fit := (Antisym.rank i).isLt.trans_le (input_cap c w)
  rw [star,slot,Fin.val_castLE,dif_pos fit,eval_plus,eval_pin,eval_pin,presence,presence]
  letI : LinearOrder (Option (window c).Y) := (inferInstance : LinearOrder (WithTop (window c).Y))
  have t : Terminal (window c).Y :=
    terminal (fun _ _ h => WithTop.coe_lt_coe.mpr h) (fun _ => WithTop.coe_lt_top _)
  change ((active a false (Compact.rank (I := Option (window c).Y) i)).eval
    (Compact.input (Deck.geometry c w)) ^^ (active a true (Compact.rank (I := Option (window c).Y) i)).eval
    (Compact.input (Deck.geometry c w))) = _
  rw [living,ordinary]
  have card := (Deck.geometry c w).card
  induction i using WithTop.recTopCoe with
  | top =>
    change (decide (Compact.rank (none : Option (window c).Y) < _) ^^
      decide (Compact.rank (none : Option (window c).Y) < _)) = _
    rw [t.last,card]
    simp
  | coe i =>
    change (decide (Compact.rank (some i) < _) ^^ decide (Compact.rank (some i) < _)) = _
    rw [t.ordinary]
    have lt := rank_below i
    rw [card,decide_eq_true (Nat.lt_succ_of_lt lt),decide_eq_true lt]
    simp

theorem cost_in (i : WithTop (window c).Y) :
    (cost a false (slot (input_cap c w) i)).eval (flat c v w x) = oddBit (feeIn c v 0 i) := by
  rw [cost,slot,Fin.val_castLE,dif_pos ((Antisym.rank i).isLt.trans_le (input_cap c w)),eval_pin]
  exact weight_in c v w x i

theorem cost_out (i : (window c).X) :
    (cost a true (slot w.size i)).eval (flat c v w x) = oddBit (feeOut c v i) := by
  rw [cost,slot,Fin.val_castLE,dif_pos ((Antisym.rank i).isLt.trans_le w.size),eval_pin]
  exact weight_out c v w x i

theorem individual (k : ℕ) (i : WithTop (window c).Y) :
    sign (oddBit (feeIn c v 0 i)) * sign (decide (i = ⊤)) ^ fee v k =
      (-1:ℂ)^feeIn c v k i := by
  rw [sign_bit]
  cases v with
  | false => simp [feeIn,fee]
  | true =>
    induction i using WithTop.recTopCoe <;> simp [feeIn,fee,Tail.colWeight,sign]

end Fourier.Staircase.Port.Phase
