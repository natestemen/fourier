import Fourier.BooleanLookup

/-!
# Physical many-to-many lookup oracles

The output is a contiguous array, in original input order. Each
query's unsigned answer is the exact residue of its matching sum.
The compute-copy-uncompute theorem applies to arbitrary initial XOR
targets. The scratch count includes the code used to build the input
records, all switches, the scan, and the inverse routing of the answers.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Frame
open Comparator Compare
variable {n k w d b m h : ℕ}

def outputs (f : Frame n k b) (m : ℕ) : Word (m*b) (n+k) := fun j =>
  let i := finProdFinEquiv.symm j
  f.reg i.1 i.2

def block (v : Bits (m*b)) (i : Fin m) : Bits b := fun j => v (finProdFinEquiv (i,j))

def answers (f : Frame n k b) (m : ℕ) (x : Bits n) : Bits (m*b) :=
  f.tape.answer (f.outputs m) x

theorem block_answers (f : Frame n k b) (m : ℕ) (x : Bits n) (i : Fin m) :
    block (f.answers m x) i = f.bits x i := by
  funext j
  simp [block,answers,outputs,Program.answer,bits]

def oracle (f : Frame n k b) (m : ℕ) : Circuit (n+k+m*b) :=
  Reversible.lower (f.tape.oracle le_rfl (f.outputs m))

theorem oracle_action (f : Frame n k b) (m : ℕ) (x : Bits n) (y : Bits (m*b)) :
    eval (f.oracle m) (EuclideanSpace.basisFun _ ℂ (layout k x y)) =
      EuclideanSpace.basisFun _ ℂ
        (layout k x (fun j => y j ^^ f.answers m x j)) :=
  f.tape.oracle_basis le_rfl _ _ _

theorem oracle_gates (f : Frame n k b) (m : ℕ) :
    (f.oracle m).length ≤ 30*k+m*b := f.tape.oracle_gates_le le_rfl _

variable (head : Fin (d+1) → Fin w) (data : Fin b → Fin w)
  (h : ℕ) (f : Frame n k w) (z : Fin (n+k))

def sortBill (h k w d b : ℕ) :=
  k + 2^h*(5*d+8*b) + 2^h*h^2*(5*(d+1)+6*w+6*b)

def mergeBill (h k w d b : ℕ) :=
  k + 2*2^h*(5*d+8*b) + 2^h*(h+1)*(5*(d+1)+6*w+6*b)

def sorted := resolve head data (2^h) (Comparator.sort h id) f z
def merged := resolve head data (2*2^h) (merge h id) f z

theorem sorted_space (h k w d b : ℕ) :
    resolveEnd (2^h) w d b (Comparator.sort h id) k ≤ sortBill h k w d b := by
  rw [resolve_size,sortBill]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (sort_price _ _)) _

theorem merged_space (h k w d b : ℕ) :
    resolveEnd (2*2^h) w d b (merge h id) k ≤ mergeBill h k w d b := by
  rw [resolve_size,mergeBill]
  exact Nat.add_le_add_left (Nat.mul_le_mul_right _ (merge_price _ _)) _

theorem sorted_gates :
    ((sorted head data h f z).oracle (2^h)).length ≤ 30*sortBill h k w d b + 2^h*b :=
  (oracle_gates _ _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left _ (sorted_space _ _ _ _ _)) _)

theorem merged_gates :
    ((merged head data h f z).oracle (2*2^h)).length ≤ 30*mergeBill h k w d b + 2*2^h*b :=
  (oracle_gates _ _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left _ (merged_space _ _ _ _ _)) _)

variable (x : Bits n) (hz : f.tape.values x z = false)
include hz

theorem sorted_lookup
    (zero : ∀ i < 2^h, requested head (f.bits x i) = true → payload data (f.bits x i) = 0)
    (i : Fin (2^h)) (req : requested head (f.bits x i) = true) :
    value (block ((sorted head data h f z).answers (2^h) x) i) =
      (∑ j : Fin (2^h), if primary head (f.bits x j) = primary head (f.bits x i)
        then payload data (f.bits x j) else 0) % 2^b := by
  rw [block_answers,←Nat.mod_eq_of_lt (value_lt _)]
  exact resolve_correct head data _ _ f z x hz (sort_support h id)
    (sort_sorted _ h Function.injective_id _) zero i.isLt req

theorem merged_lookup
    (lo : Ordered (key head) id (f.bits x) (2^h))
    (hi : Ordered (key head) (upper id (2^h)) (f.bits x) (2^h))
    (zero : ∀ i < 2*2^h, requested head (f.bits x i) = true → payload data (f.bits x i) = 0)
    (i : Fin (2*2^h)) (req : requested head (f.bits x i) = true) :
    value (block ((merged head data h f z).answers (2*2^h) x) i) =
      (∑ j : Fin (2*2^h), if primary head (f.bits x j) = primary head (f.bits x i)
        then payload data (f.bits x j) else 0) % 2^b := by
  rw [block_answers,←Nat.mod_eq_of_lt (value_lt _)]
  exact resolve_correct head data _ _ f z x hz (merge_support h id)
    (merge_sorted _ h Function.injective_id _ lo hi) zero i.isLt req

end Fourier.CliffordT.Boolean.Arithmetic.Frame
