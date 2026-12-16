import Fourier.PaddedMinor
import Fourier.SeedRates
import Fourier.FmmStrict

/-!
# Public power-of-two particle capacity

Round once per public call. The cost comparison is against the original
plan, including when K is one. The grid and requested precision stay
unchanged and the same code alphabet applies on every degree sector.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.FiniteExterior.Plan
open Layout
variable (a : Plan)

def height := ceilLog a.K
def round : Plan := ⟨2^a.height,a.d,a.r,by exact Nat.two_pow_pos _⟩

theorem covered : a.K ≤ a.round.K := ceilLog_cover _

theorem overhead : a.round.K ≤ 2*a.K := by
  change 2^a.height ≤ 2*a.K
  cases e : a.height with
  | zero => have := a.positive; simp; omega
  | succ i =>
    have sm : 2^i < a.K := lt_of_not_ge fun h => by
      have : a.height ≤ i := ceilLog_le_iff.mpr h
      omega
    rw [pow_succ]
    omega

theorem depth_round : a.round.D ≤ 2*a.D := by
  have h : a.round.f ≤ a.f+1 := by
    apply ceilLog_le_iff.mpr
    rw [pow_succ]
    have z := a.overhead
    have q : a.K+1 ≤ 2^a.f := ceilLog_cover _
    omega
  change 2+a.d+a.round.f+a.r ≤ 2*(2+a.d+a.f+a.r)
  omega

theorem cost_round (j : ℕ) : a.round.K*a.round.D^j ≤ 2^(j+1)*a.K*a.D^j := by
  apply (Nat.mul_le_mul a.overhead (Nat.pow_le_pow_left a.depth_round j)).trans
  exact le_of_eq (by rw [mul_pow,pow_succ]; ring)

end Fourier.FiniteExterior.Plan

namespace Fourier.Fmm.Strict
open FiniteExterior
variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
    (S : Strict a X Y)

def rounded : Strict a.round X Y where
  x := S.x
  y := S.y
  a := S.a
  b := S.b
  x_grid := S.x_grid
  y_grid := S.y_grid
  x_inj := S.x_inj
  y_inj := S.y_inj
  disjoint := S.disjoint
  card := S.card
  cap := S.cap.trans a.covered
  a_pos := S.a_pos
  b_pos := S.b_pos
  a_sq := S.a_sq
  b_sq := S.b_sq

theorem same_matrix : S.rounded.geom.matrix = S.geom.matrix := rfl

end Fourier.Fmm.Strict

namespace Fourier.CliffordT.Antisym
open FiniteExterior Exterior.Padding
variable {α : Type} [LinearOrder α] [Fintype α] (a : Plan) (cap : Fintype.card α ≤ a.K)

abbrev bits (a : Plan) := seedBits a.round

def rank (x : α) := (Fintype.orderIsoFinOfCardEq α rfl).symm x

include cap in
omit [LinearOrder α] in
theorem enough : 2^a.height + Fintype.card α ≤ 2^bits a := by
  have k : a.round.K+1 ≤ 2^a.round.f := Layout.ceilLog_cover _
  have t : a.round.f+1 ≤ bits a := by
    have := a.round.width_bound
    have := a.round.size_pos
    unfold bits seedBits
    omega
  apply le_trans _ (Nat.pow_le_pow_right (by decide : 0 < 2) t)
  rw [pow_succ]
  change a.round.K + _ ≤ _
  have := a.covered
  omega

def symbol (i : Alphabet (2^a.height) α) : Codeword (bits a) :=
  Fin.castLE (enough a cap)
    (Sum.elim (Fin.castAdd (Fintype.card α)) (fun x => (rank x).natAdd (2^a.height)) (ofLex i))

def labels : Alphabet (2^a.height) α ↪o Codeword (bits a) :=
  OrderEmbedding.ofStrictMono (symbol a cap) (by
    intro i j
    obtain ⟨x|x,rfl⟩ := toLex.surjective i <;>
      obtain ⟨y|y,rfl⟩ := toLex.surjective j <;> intro t
    · change x.val < y.val
      exact Fin.lt_def.mp (show x < y from Sum.Lex.inl_lt_inl_iff.mp t)
    · change x.val < 2^a.height + (rank y).val
      omega
    · exact False.elim ((Sum.Lex.inl_lt_inr y x).not_gt t)
    · have h : rank x < rank y :=
        (Fintype.orderIsoFinOfCardEq α rfl).symm.strictMono (Sum.Lex.inr_lt_inr_iff.mp t)
      exact Fin.lt_def.mpr (Nat.add_lt_add_left h _))

theorem preparation :
    2*(prepare a.height (bits a)).length ≤ 3200000*a.K*a.D^3 ∧
    Boolean.Arithmetic.Transfer.wires a.height (bits a) ≤ 17600*a.K*a.D^3 := by
  obtain ⟨l,w⟩ := slots a.round (show 2^a.height ≤ a.round.K from le_rfl)
  unfold bits
  have m : a.round.K*a.round.D^3 ≤ 16*a.K*a.D^3 := a.cost_round 3
  constructor <;> linarith only [l,w,m]

end Fourier.CliffordT.Antisym
