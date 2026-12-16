import Fourier.FmmMassCircuit
import Fourier.FmmRawCircuit

/-!
# Complete mass preparation from unsorted coordinates

The word depends only on the public plan. It places all ordinary masses
in coordinate order. The original coordinates and live charges are
preserved, all intermediate arrays are restored, and the star mass is
a public constant. Counts include the physical input and output wires.
-/

namespace Fourier.Fmm.Integer.Physical
open FiniteExterior CliffordT CliffordT.Boolean Shared

variable (a : Plan)

def src := Raw.prepared a (height a)
def wires := MassCircuit.wires (src a) (height a)
def circuit : Circuit (wires a) := MassCircuit.circuit (src a) (height a)

def state (x : Bits (Raw.length a (height a))) (y : Fin (2^height a) → Bits a.R) :
    Bits (wires a) := MassCircuit.state (src a) (height a) x y

def masses := Final.entries (src a) (height a)

theorem clean (x : Bits (Raw.length a (height a))) :
    eval (circuit a) (EuclideanSpace.basisFun _ ℂ (state a x (fun _ _ => false))) =
      EuclideanSpace.basisFun _ ℂ (state a x (masses a x)) :=
  MassCircuit.clean _ _ _

private theorem big : LogBank.width a ≤ 17000000*a.D^2 := by
  have := a.word_bound
  have e := Nat.one_le_pow 2 a.D a.size_pos
  rw [LogBank.width,Expression.mag_eq]
  omega

theorem log_work : LogBank.cost a ≤ 10^20*a.D^5 := by
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left 4500 a.p_bound) (Nat.pow_le_pow_left (big a) 2)).trans
  linarith only [Nat.zero_le (a.D^5)]

theorem finish_work : Final.cost a ≤ 10^20*a.D^5 := by
  have h : 11*(a.d*4+2)+1500*(a.p+1) ≤ 73000*a.D := by
    have := a.p_bound
    have := a.depth
    omega
  have q := Nat.mul_le_mul h (Nat.pow_le_pow_left (big a) 2)
  have t := Nat.pow_le_pow_right a.size_pos (by decide : 1 ≤ 5)
  rw [pow_one] at t
  unfold Final.cost
  unfold LogBank.width at q
  linarith only [q,a.record_bound,t,Nat.zero_le (a.D^5)]

private theorem prefix_count :
    Raw.length a (height a) + (src a).scratch (height a) ≤ 10^13*a.K*a.D^5 :=
  (Nat.le_add_right _ _).trans (Raw.total_wires a)

private theorem slots : LogBank.cells a (height a) ≤ 16*a.K*a.D := by
  have h : a.d ≤ a.D := by have := a.depth; omega
  unfold LogBank.cells
  apply (Nat.mul_le_mul (Nat.mul_le_mul_right _ h) (capacity a).2).trans
  exact le_of_eq (by ring)

private theorem grow (i j : ℕ) (le : i ≤ j) : a.K*a.D^i ≤ a.K*a.D^j :=
  Nat.mul_le_mul_left _ (Nat.pow_le_pow_right a.size_pos le)

theorem space : wires a ≤ 10^21*a.K*a.D^5 := by
  have base := prefix_count a
  have h := Nat.mul_le_mul (slots a) (big a)
  have r := Nat.mul_le_mul (capacity a).2 a.record_bound
  have t : a.D^5 ≤ a.K*a.D^5 :=
    by simpa only [one_mul] using Nat.mul_le_mul_right (a.D^5) a.positive
  change Raw.length a (height a) + (src a).scratch (height a) + LogBank.cost a +
      LogBank.cells a (height a)*LogBank.width a + Final.cost a + 2^height a*a.R ≤ _
  linarith only [base,h,r,t,log_work a,finish_work a,grow a 1 5 (by decide),
    grow a 3 5 (by decide),Nat.zero_le (a.K*a.D^5)]

theorem gates : (circuit a).length ≤ 10^24*a.K*a.D^6 := by
  have hist : (src a).scratch (height a) ≤ 10^13*a.K*a.D^5 :=
    (Nat.le_add_left _ _).trans (prefix_count a)
  have t := Nat.mul_le_mul (slots a)
    (Nat.add_le_add (Nat.mul_le_mul_left 30 (log_work a)) (big a))
  have r := Nat.mul_le_mul (capacity a).2
    (Nat.add_le_add (Nat.mul_le_mul_left 30 (finish_work a)) a.record_bound)
  apply (MassCircuit.gates (src a) (height a)).trans
  linarith only [hist,t,r,grow a 1 6 (by decide),grow a 3 6 (by decide),
    grow a 5 6 (by decide),Nat.zero_le (a.K*a.D^6)]

variable {a} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y) (pos : (X ⊕ Y) ↪ Fin (2^height a))

theorem row (i : X) :
    Compare.value (masses a (Raw.input S pos) (Raw.location S pos (.inl i))) = S.rowWord i :=
  Final.row (Raw.encodes S pos) i

theorem col (j : Y) :
    Compare.value (masses a (Raw.input S pos) (Raw.location S pos (.inr j))) = S.colWord (some j) :=
  Final.col (Raw.encodes S pos) j

theorem inactive (i : Fin (2^height a)) (hi : i ∉ Set.range (Raw.location S pos)) :
    Compare.value (masses a (Raw.input S pos) i) = 0 :=
  Final.padding (Raw.encodes S pos) i hi

end Fourier.Fmm.Integer.Physical
