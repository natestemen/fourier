import Fourier.StaircaseParticle
import Fourier.BatchPrecision

/-!
# One chronological list for all particle walks

Every launch and phase test has access to the same tape. Its contract
covers the joint signal space with arbitrary seed and flags. The
conjugated tests therefore implement the tensor of individual range
reflections. Disabled letters bypass every layer, including the minus
sign of the left reflection.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior Exterior Exterior.Padding Exterior.Batch CliffordT
open Fmm.Square.Pulse (mark mark_iso)

variable {Ω X Y T : Type} [Fintype Ω] [Fintype X] [Fintype Y] [Fintype T]
    [LinearOrder Ω] [LinearOrder X] [LinearOrder Y] {k q N : ℕ}

omit [Fintype Y] [Fintype Ω] [LinearOrder X] [LinearOrder Y] [LinearOrder Ω] in
theorem padded_mul (N : ℕ) (U : Matrix Ω X ℂ) (V : Matrix X Y ℂ) :
    extend N U * extend N V = extend N (U*V) := by
  rw [extend,extend,extend,Matrix.submatrix_mul_equiv,Matrix.fromBlocks_multiply]
  simp

omit [Fintype Y] [Fintype Ω] [LinearOrder Y] [LinearOrder Ω] in
theorem padded_dagger (N : ℕ) (U : Matrix Ω Y ℂ) :
    (extend N U)ᴴ = extend N Uᴴ := by
  rw [extend,extend,Matrix.conjTranspose_submatrix,Matrix.fromBlocks_conjTranspose]
  simp

structure Packet (q : ℕ) where
  right : Circuit q
  left : Circuit q
  testRight : Circuit q
  testLeft : Circuit q

def conjugate (u z : Circuit q) : Circuit q := reverse u ++ (z ++ u)

namespace Packet
variable (w : Packet q)

def round : Circuit q := conjugate w.left w.testLeft ++ conjugate w.right w.testRight

def prefixWord : ℕ → Circuit q
  | 0 => w.right
  | i+1 => prefixWord i ++ w.round

def program (r : ℕ) := w.prefixWord r ++ reverse w.left

theorem length (r : ℕ) : (w.program r).length =
    (2*r+1)*(w.right.length+w.left.length) + r*(w.testRight.length+w.testLeft.length) := by
  have h (i : ℕ) : (w.prefixWord i).length = w.right.length + i*w.round.length := by
    induction i with
    | zero => simp [prefixWord]
    | succ i ih => rw [prefixWord,List.length_append,ih]; ring
  rw [program,List.length_append,h,reverse_length]
  simp only [round,conjugate,List.length_append,reverse_length]
  ring

variable (J : Port T k q (Alphabet N Ω)) (R L : Op Ω)
    (E : Matrix Ω Y ℂ) (F : Matrix Ω X ℂ)

structure Implements (η : ℝ) : Prop where
  hr : Rᴴ * R = 1
  hl : Lᴴ * L = 1
  he : Eᴴ * E = 1
  hf : Fᴴ * F = 1
  right : Runs J J w.right (extend N R) η
  left : Runs J J w.left (extend N L) η
  testRight : Runs J J w.testRight (extend N (mark E)) 0
  testLeft : Runs J J w.testLeft (extend N (-mark F)) 0

variable {w J R L E F} {η : ℝ}

theorem conjugated {U P : Op Ω} (hu : Uᴴ * U = 1) (hp : Pᴴ * P = 1)
    {u z : Circuit q} (a : Runs J J u (extend N U) η) (b : Runs J J z (extend N P) 0) :
    Runs J J (conjugate u z) (extend N (mirror U P)) (2*η) := by
  have inv := a.back (mul_eq_one_comm.mp (Padding.columns _ hu))
  rw [padded_dagger] at inv
  have done := inv.thenDo (b.thenDo a (Padding.columns _ hp))
    (Padding.columns _ (inverse_iso hu))
  rw [padded_mul,padded_mul,Matrix.mul_assoc] at done
  exact done.weaken (le_of_eq (by ring))

variable (v : w.Implements J R L E F η)

include v in
theorem Implements.one : Runs J J w.round (extend N (cycle R L E F)) (4*η) := by
  have neg : (-mark F)ᴴ * (-mark F) = 1 := by
    rw [Matrix.conjTranspose_neg,Matrix.neg_mul,Matrix.mul_neg,mark_iso _ v.hf]
    abel
  have b := conjugated v.hl neg v.left v.testLeft
  have a := conjugated v.hr (mark_iso _ v.he) v.right v.testRight
  have done := b.thenDo a (Padding.columns _ (product_iso v.hl (product_iso neg (inverse_iso v.hl))))
  rw [padded_mul] at done
  exact done.weaken (le_of_eq (by ring))

include v in
theorem Implements.prefix (r : ℕ) :
    Runs J J (w.prefixWord r) (extend N (layers R L E F r)) ((4*(r:ℝ)+1)*η) := by
  induction r with
  | zero => simpa only [Nat.cast_zero,mul_zero,zero_add,one_mul,prefixWord,layers] using v.right
  | succ r ih =>
    have done := ih.thenDo v.one (Padding.columns _ (layers_iso v.hr v.hl v.he v.hf r))
    rw [padded_mul] at done
    exact done.weaken (le_of_eq (by push_cast; ring))

include v in
theorem Implements.full (p : Plan) :
    Runs J J (w.program p.rounds) (extend N (finalMatrix R L E F p.rounds))
      (p.launches*η) := by
  have done := (v.prefix p.rounds).thenDo
    (v.left.back (mul_eq_one_comm.mp (Padding.columns _ v.hl)))
    (Padding.columns _ (layers_iso v.hr v.hl v.he v.hf _))
  rw [padded_dagger,padded_mul] at done
  exact done.weaken (le_of_eq (by unfold Plan.launches; push_cast; ring))

include v in
theorem Implements.live (p : Plan) {A : Matrix X Y ℂ} (ha : Aᴴ * A = 1)
    (cross : (L*F)ᴴ * (R*E) = (Real.sin (Fmm.angle p) : ℂ) • A)
    {I : Port T k q (Alphabet N Y)} {O : Port T k q (Alphabet N X)}
    (src : ∀ z, I z = J (action (extend N E) z))
    (dst : ∀ z, O z = J (action (extend N F) z)) :
    Runs I O (w.program p.rounds) (extend N A) (p.launches*η) := by
  intro z
  have done := v.full p (action (extend N E) z)
  rw [← Batch.compose,padded_mul,transfer v.hr v.hl v.he v.hf p ha cross,
    ← padded_mul,Batch.compose,Batch.norm (Padding.columns _ v.he)] at done
  rw [src,dst]
  exact done

end Packet
end Fourier.Staircase.Particle
