import Fourier.StaircaseProfileTick

/-!
# Counting the occupied prefix of one reserved edge

In the compressed edge code the stored coordinate pairs come first,
followed by all-zero padding. XORing adjacent binary lengths on each
occupied address therefore produces the active length exactly.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Boolean.Compare

variable {m h q w s l n : ℕ}

def seqAt (f : Fin n → Circuit l) : ∀ j, j ≤ n → Circuit l
  | 0,_ => []
  | j+1,h => seqAt f j (Nat.le_of_succ_le h) ++ f ⟨j,h⟩

def run (f : Fin n → Circuit l) := seqAt f n le_rfl

theorem run_price (f : Fin n → Circuit l) (price : ℕ → ℕ)
    (ok : ∀ i, (f i).length ≤ price i.val) :
    (run f).length ≤ ∑ i ∈ Finset.range n, price i := by
  have aux (j : ℕ) (hj : j ≤ n) : (seqAt f j hj).length ≤ ∑ i ∈ Finset.range j, price i := by
    induction j with
    | zero => simp [seqAt]
    | succ j ih =>
      rw [seqAt,List.length_append,Finset.sum_range_succ]
      exact Nat.add_le_add (ih _) (ok _)
  exact aux _ _

theorem run_at (f : Fin n → Circuit l) (stage : ℕ → State l)
    (ok : ∀ i, eval (f i) (stage i.val) = stage (i.val+1)) :
    eval (run f) (stage 0) = stage n := by
  have aux (j : ℕ) (hj : j ≤ n) : eval (seqAt f j hj) (stage 0) = stage j := by
    induction j with
    | zero => rw [seqAt,eval_nil]
    | succ j ih => rw [seqAt,eval_append,ih];exact ok _
  exact aux _ _

structure Counter (w q s : ℕ) where
  width : ℕ
  fits : width ≤ s
  read : Fin width → Fin w → Fin q

namespace Counter
variable (C : Counter w q s) (i : Fin h) (p : ℕ) (le : w ≤ m+2)

def word := run (fun j : Fin C.width => Tick.pulse i (C.read j) j.val p le)

theorem cost : (C.word i p le).length ≤ s * (303*(m+2)) := by
  apply (run_price _ (fun _ => 303*(m+2)) (fun _ => Tick.price _ _ _ _ _)).trans
  simpa using Nat.mul_le_mul_right (303*(m+2)) C.fits

variable (z : Fields m h) (tag : Bits q) (k : ℕ)

def Reports := k ≤ C.width ∧ ∀ j, 0 < value (tag ∘ C.read j) ↔ j.val < k

def level (j : ℕ) := Function.update z i (Digit.binary _ (min j k))

theorem apply (report : C.Reports tag k) (zero : z i = blank _) :
    eval (C.word i p le) (state p (fun _ => blank _) z tag) =
      state p (fun _ => blank _) (Function.update z i (Digit.binary _ k)) tag := by
  have beginAt : level i z k 0 = z := by
    rw [level,Nat.zero_min,Toggle.zero_bits,← zero,Function.update_eq_self]
  have endAt : level i z k C.width = Function.update z i (Digit.binary _ k) := by
    rw [level,min_eq_right report.1]
  have act (j : Fin C.width) :
      eval (Tick.pulse i (C.read j) j.val p le)
          (state p (fun _ => blank _) (level i z k j.val) tag) =
        state p (fun _ => blank _) (level i z k (j.val+1)) tag := by
    apply Tick.next
    · intro l hl; simp only [level,Function.update_of_ne hl]
    · intro h
      have lt := (report.2 j).mp h
      simp only [level,Function.update_self,min_eq_left lt.le,min_eq_left (Nat.succ_le_of_lt lt),and_self]
    · intro h
      have ge := le_of_not_gt (mt (report.2 j).mpr h)
      simp only [level,Function.update_self,min_eq_right ge,min_eq_right (le_trans ge (Nat.le_succ _))]
  have e := run_at _ (fun t => state p (fun _ => blank _) (level i z k t) tag) act
  simp only [beginAt,endAt] at e
  exact e

end Counter
end Fourier.Staircase.Profile.Factor
