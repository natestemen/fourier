import Fourier.StaircaseCauchyControl
import Fourier.StaircaseStripPublic

/-!
# Composable physical words for endpoint preparations

A word is paired with the exact unitary obtained before discretizing its
rotations. The bound holds on the whole physical space. It therefore
composes on signed superpositions, also in reverse order.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Rotation

structure Pulse (q : ℕ) where
  gates : Circuit q
  exactOp : Unitary q
  err : ℝ
  nonneg : 0 ≤ err
  close : Switch.Close gates exactOp err

namespace Pulse
variable {q : ℕ}

def literal (c : Circuit q) : Pulse q where
  gates := c
  exactOp := eval c
  err := 0
  nonneg := le_rfl
  close x := by simp

def empty (q : ℕ) := literal (q := q) []

def thenDo (A B : Pulse q) : Pulse q where
  gates := A.gates ++ B.gates
  exactOp := A.exactOp.trans B.exactOp
  err := A.err + B.err
  nonneg := add_nonneg A.nonneg B.nonneg
  close x := by
    rw [eval_append,LinearIsometryEquiv.trans_apply,add_mul]
    refine (dist_triangle _ (eval B.gates (A.exactOp x)) _).trans ?_
    rw [(eval B.gates).isometry.dist_eq]
    exact add_le_add (A.close _) ((B.close _).trans_eq (by rw [A.exactOp.norm_map]))

def undo (A : Pulse q) : Pulse q where
  gates := reverse A.gates
  exactOp := A.exactOp.symm
  err := A.err
  nonneg := A.nonneg
  close x := by
    rw [eval_reverse,← (eval A.gates).isometry.dist_eq ((eval A.gates).symm x) _,
      LinearIsometryEquiv.apply_symm_apply,dist_comm]
    have h := A.close (A.exactOp.symm x)
    rw [LinearIsometryEquiv.apply_symm_apply,LinearIsometryEquiv.norm_map] at h
    exact h

@[simp] theorem length_then (A B : Pulse q) :
    (A.thenDo B).gates.length = A.gates.length + B.gates.length :=
  List.length_append

@[simp] theorem length_undo (A : Pulse q) : A.undo.gates.length = A.gates.length :=
  reverse_length _

@[simp] theorem err_then (A B : Pulse q) : (A.thenDo B).err = A.err + B.err := rfl
@[simp] theorem err_undo (A : Pulse q) : A.undo.err = A.err := rfl
@[simp] theorem err_literal (g : Circuit q) : (literal g).err = 0 := rfl
@[simp] theorem gates_literal (g : Circuit q) : (literal g).gates = g := rfl

theorem step (A B : Pulse q) (x : State q) :
    (A.thenDo B).exactOp x = B.exactOp (A.exactOp x) := rfl

theorem cancel (A : Pulse q) (x : State q) : A.undo.exactOp (A.exactOp x) = x :=
  A.exactOp.symm_apply_apply x

theorem literal_at (g : Circuit q) (x : State q) : (literal g).exactOp x = eval g x := rfl
theorem empty_at (x : State q) : (empty q).exactOp x = x := rfl

end Pulse
end Fourier.Staircase.Profile
