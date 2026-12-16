import Fourier.FmmUnsorted

/-!
# Uniform unsorted-input moment preparation, at physical gate level

The circuit is generated from just (K,d,r). The first two bounds
include the actual input sorter and count all wires, not just scratch.
The basis-column equality permits arbitrary entangled spectators by
linearity. In the zero-target specialization each block is the exact
signed moment, in sorted-point order.
-/

namespace Fourier.Fmm.Shared.Raw
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable (a : Plan)

def wires := length a (height a) + (prepared a (height a)).scratch (height a) +
  Input.count a (height a)

def circuit : Circuit (wires a) := (prepared a (height a)).circuit (height a)

private theorem size_bound : size a ≤ 1000003*a.D^2 := by
  have hw := a.word_bound
  have hd := a.depth
  have h : a.D ≤ a.D^2 := le_self_pow₀ a.size_pos (by decide)
  unfold size
  rw [span_eq]
  omega

private theorem height_bound : height a ≤ 2*a.D := by
  have := a.width_bound
  have := a.size_pos
  unfold height
  omega

private theorem input_size : length a (height a) ≤ 10^7*a.K*a.D^5 := by
  have hw := size_bound a
  have hc := (capacity a).2
  unfold length
  calc
    _ ≤ 4*a.K * (1000003*a.D^2) := by gcongr
    _ ≤ _ := by
      have h := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 2 ≤ 5))
      linarith only [h,Nat.zero_le (a.K*a.D^5)]

private theorem sort_size : offset a (height a) ≤ 10^9*a.K*a.D^5 := by
  have hw := size_bound a
  have hc := (capacity a).2
  have hh := height_bound a
  have hd : a.d ≤ a.D := by have := a.depth; omega
  apply (Frame.forward_gates (size a) a.d (height a) 2).trans
  calc
    _ ≤ 2+4*a.K*(2*a.D)^2*(5*a.D + 6*(1000003*a.D^2)) := by gcongr
    _ ≤ _ := by
      have h₃ := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 3 ≤ 5))
      have h₄ := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right a.size_pos (by decide : 4 ≤ 5))
      have h₅ : 1 ≤ a.K*a.D^5 := Nat.mul_pos a.positive (Nat.pow_pos a.size_pos)
      linarith only [h₃,h₄,h₅]

theorem total_wires : wires a ≤ 10^13*a.K*a.D^5 := by
  unfold wires
  have h := (prepared a (height a)).compiled_space
  linarith only [h,input_size a,sort_size a,Nat.zero_le (a.K*a.D^5)]

theorem total_gates : (circuit a).length ≤ 10^14*a.K*a.D^5 := by
  unfold circuit
  have h := (prepared a (height a)).compiled_gates
  refine h.trans ?_
  linarith only [sort_size a,Nat.zero_le (a.K*a.D^5)]

def state (x : Bits (length a (height a))) (y : Bits (Input.count a (height a))) :
    Bits (wires a) := layout ((prepared a (height a)).scratch (height a)) x y

def answers := (prepared a (height a)).answer (height a)

theorem action (x : Bits (length a (height a))) (y : Bits (Input.count a (height a))) :
    eval (circuit a) (EuclideanSpace.basisFun _ ℂ (state a x y)) =
      EuclideanSpace.basisFun _ ℂ (state a x (fun j => y j ^^ answers a x j)) :=
  (prepared a (height a)).clean _ _ _

theorem clean (x : Bits (length a (height a))) :
    eval (circuit a) (EuclideanSpace.basisFun _ ℂ (state a x (fun _ => false))) =
      EuclideanSpace.basisFun _ ℂ (state a x (answers a x)) := by
  rw [action]
  simp

variable {a} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  (S : Strict a X Y)

theorem canonical_answer (b : Band a.d) (r : Fin (a.p+1)) (i : X ⊕ Y) :
    signed a (Frame.block (m := Input.widthOut a (height a)) (b := span a)
      (answers a (input S (canonical S)))
      (Input.index a (height a) (b,r,location S (canonical S) i))) =
      Evaluator.moment S.x S.y a b (Evaluator.point S.x S.y i) r :=
  exact S (canonical S) b r i

end Fourier.Fmm.Shared.Raw
