import Fourier.StaircasePortModes
import Fourier.BooleanForward
import Fourier.BooleanBatch
import Fourier.ProbabilityTape

/-!
# Occupation compaction by a fixed sorting word

The address and the occupancy bit form an (h+1)-bit integer. The
permutation appears only in the correctness proof. All comparators
and data references in the program are chosen from h alone.
-/

noncomputable section
namespace Fourier.Staircase.Port.Sorter
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

variable (h : ℕ)

def anyPin : Fin (2^h) := ⟨0,Nat.two_pow_pos _⟩

def raw : Arithmetic.Frame (2^h) 2 (h+1) where
  tape := seed .nil (anyPin h)
  reg i := Fin.snoc (α := fun _ => Fin (2^h+2)) (literal (zeroRef (2^h)) (oneRef (2^h)) h i)
    ((if hi : i < 2^h then (⟨i,hi⟩ : Fin (2^h)) else anyPin h).castAdd 2)

def size := Arithmetic.Frame.forwardEnd (h+1) (h+1) (Comparator.sort h id) 2

theorem ge : 2 ≤ size h := Arithmetic.Frame.forward_ge _ _ _ _

theorem bound : size h ≤ 2 + 11*2^h*h^2*(h+1) := by
  refine (Arithmetic.Frame.forward_gates _ _ _ _).trans ?_
  exact le_of_eq (by ring)

def sorted : Arithmetic.Frame (2^h) (size h) (h+1) :=
  Arithmetic.Frame.forward id (Comparator.sort h id) (raw h) (zeroRef (2^h))

def zero := lift (n := 2^h) (ge h) (zeroRef (2^h))
def one := lift (n := 2^h) (ge h) (oneRef (2^h))

theorem keep : Keeps (raw h).tape (sorted h).tape := Arithmetic.Frame.forward_keeps _ _ _ _

variable (x : Bits (2^h))

theorem off : (sorted h).tape.values x (zero h) = false :=
  ((keep h).use (ge h) x _).trans (seed_zero _ _ _)

theorem onBit : (sorted h).tape.values x (one h) = true :=
  ((keep h).use (ge h) x _).trans (seed_one _ _ _)

theorem raw_high (i : Fin (2^h)) : (raw h).bits x i (Fin.last h) = x i := by
  rw [Arithmetic.Frame.bits,Function.comp_apply,raw]
  simp only [Fin.snoc_last,dif_pos i.isLt]
  exact seed_keeps .nil _ x i _ rfl

theorem raw_value (i : Fin (2^h)) : Compare.value ((raw h).bits x i) = score x i := by
  rw [value_last,raw_high,score]
  congr 1
  have e : (raw h).bits x i ∘ Fin.castSucc =
      (raw h).tape.values x ∘ literal (zeroRef (2^h)) (oneRef (2^h)) h i.val := by
    funext j
    simp only [Function.comp_apply,Arithmetic.Frame.bits,raw,Fin.snoc_castSucc]
  rw [e]
  exact read_literal _ _ _ _ (seed_zero _ _ _) (seed_one _ _ _) _ _ i.isLt

def key := @Arithmetic.Frame.key (h+1) (h+1) id

def route : Equiv.Perm (Fin (2^h)) :=
  Comparator.finiteRoute (key h) ((raw h).bits x) (Comparator.sort_support h id)

theorem result : (sorted h).bits x =
    Comparator.run (key h) (Comparator.sort h id) ((raw h).bits x) :=
  Arithmetic.Frame.forward_action _ _ _ _ _ (seed_zero _ _ _)

theorem placed (i : Fin (2^h)) : (sorted h).bits x i = (raw h).bits x (route h x i) := by
  rw [result,Comparator.routed]
  rfl

theorem number (i : Fin (2^h)) :
    read (sorted h).tape ((sorted h).reg i) x = score x (route h x i) := by
  change Compare.value ((sorted h).bits x i) = _
  rw [placed,raw_value]

theorem high (i : Fin (2^h)) :
    (sorted h).tape.values x ((sorted h).reg i (Fin.last h)) = x (route h x i) := by
  change (sorted h).bits x i (Fin.last h) = _
  rw [placed,raw_high]

theorem ordered : Monotone (score x ∘ route h x) := by
  intro i j lt
  rcases lt.eq_or_lt with e|e
  · rw [e]
  have order : Comparator.Ordered (key h) id ((sorted h).bits x) (2^h) := by
    rw [result]
    exact Comparator.sort_sorted _ _ Function.injective_id _
  have ord := order i j e j.isLt
  simp only [id_eq,key,Arithmetic.Frame.key,Function.comp_id,placed,raw_value,Int.ofNat_le] at ord
  exact ord

end Fourier.Staircase.Port.Sorter
