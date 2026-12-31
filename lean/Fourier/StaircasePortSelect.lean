import Fourier.StaircasePortSort
import Fourier.FmmOperands

/-!
# Filling the vacant prefix with ordered dummy letters

A linear batch of output multiplexers follows the sort. The predicate
is the most significant digit of the sorted key. Padding to seed width
is done entirely by wire references.
-/

noncomputable section
namespace Fourier.Staircase.Port.Sorter
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

variable (h : ℕ)

def choose (i : ℕ) {l : ℕ} (le : size h ≤ l) (P : Program (2^h) l) :=
  selectWord P (lift le ((sorted h).reg i (Fin.last h))) (h+1)
    (lift le ∘ (sorted h).reg i) (lift le ∘ literal (zero h) (one h) (h+1) i)

def selectors : Arithmetic.Batch (Fin (h+1)) (2^h) (size h) where
  endAt _ l := l + 3*(h+1)
  ge _ _ := Nat.le_add_right _ _
  make i {_} le P := ⟨(choose h i le P).program,(choose h i le P).digits⟩
  keeps _ {_} _ _ := select_keeps _ _ _ _

def cost := (selectors h).size (2^h)

def tape : Ports (ℕ × Fin (h+1)) (2^h) (cost h) :=
  (selectors h).compile (sorted h).tape (zero h) (2^h)

theorem price : cost h ≤ 2 + 14*2^h*(h+1)^3 := by
  refine ((selectors h).size_le (c := 3*(h+1)) (fun _ _ _ => le_rfl)).trans ?_
  have := bound h
  have sub := Nat.mul_le_mul_right (h+1) (Nat.mul_le_mul_left (2^h)
    (Nat.pow_le_pow_left (Nat.le_succ h) 2))
  have low := Nat.mul_le_mul_left (2^h) (show h+1 ≤ (h+1)^3 by
    exact le_self_pow₀ (by omega) (by decide))
  linarith only [this,sub,low]

theorem kept : Keeps (sorted h).tape (tape h).tape :=
  Arithmetic.Batch.compile_keeps _ _ _ _

def z := lift (n := 2^h) ((selectors h).size_ge (2^h)) (zero h)
def u := lift (n := 2^h) ((selectors h).size_ge (2^h)) (one h)

variable (x : Bits (2^h))

theorem zero_bit : (tape h).tape.values x (z h) = false :=
  ((kept h).use _ _ _).trans (off h x)

theorem one_bit : (tape h).tape.values x (u h) = true :=
  ((kept h).use _ _ _).trans (onBit h x)

theorem result_at (i : Fin (2^h)) :
    Compare.value (fun j => (tape h).bits x (i.val,j)) = output x (route h x) i := by
  let spec := fun (t : ℕ) (v : Bits (h+1)) => ∀ lt : t < 2^h,
    Compare.value v = output x (route h x) ⟨t,lt⟩
  suffices ∀ t < 2^h, ∀ {l} (le : size h ≤ l) (P : Program (2^h) l),
      Keeps (sorted h).tape P → spec t (((selectors h).make t le P).bits x) from
    (selectors h).compile_correct (sorted h).tape (zero h) x spec this i i.isLt i.isLt
  intro t ht l le P retained lt
  change (choose h t le P).number x = _
  rw [choose,select_read,retained.use,retained.read,retained.read,
    high h x ⟨t,ht⟩,number h x ⟨t,ht⟩,read_literal _ _ _ _ (off h x) (onBit h x) _ _
      (show t < 2^(h+1) by rw [pow_succ]; omega)]
  rfl

def refs {w : ℕ} (wide : h+1 ≤ w) (i : Fin (2^h)) : Word w (2^h+cost h) :=
  Fmm.Operands.pad (z h) (fun j => (tape h).output (i.val,j)) wide

theorem value {w : ℕ} (wide : h+1 ≤ w) (i : Fin (2^h)) :
    read (tape h).tape (refs h wide i) x = output x (route h x) i := by
  rw [refs,Fmm.Operands.pad_read _ _ _ _ _ (zero_bit h x)]
  exact result_at h x i

variable (a : FiniteExterior.Plan) {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Exterior.Basis α k)

theorem answer (i : Fin (2^a.height)) :
    (tape a.height).tape.values (occupied a ca P) ∘ refs a.height (width a) i =
      Digit.binary (Antisym.bits a) (bank a ca hk P i).val := by
  apply Digit.value_injective
  rw [Digit.binary_value _ _ (bank a ca hk P i).isLt]
  exact (value _ _ _ i).trans (sorted_bank a ca hk P _ (ordered _ _) i)

end Fourier.Staircase.Port.Sorter
