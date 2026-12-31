import Fourier.StaircaseProfilePulse

/-!
# A fixed chronological word of pulses

The partial product through j is convenient for the two tensor
indices of the tableau and permutation families.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile

variable {q n : ℕ}

def series (A : ∀ i : ℕ, i < n → Pulse q) : ∀ j : ℕ, j ≤ n → Pulse q
  | 0,_ => Pulse.empty q
  | j+1,h => (series A j (Nat.le_of_succ_le h)).thenDo (A j h)

def all (A : ∀ i : ℕ, i < n → Pulse q) := series A n le_rfl

theorem length_bound (A : ∀ i : ℕ, i < n → Pulse q) {r : ℕ → ℕ} {k : ℕ}
    (one : ∀ i (hi : i < n), (A i hi).gates.length ≤ r i * k) :
    (all A).gates.length ≤ (∑ i ∈ Finset.range n, r i) * k := by
  have partialSum (j : ℕ) (hj : j ≤ n) :
      (series A j hj).gates.length ≤ (∑ i ∈ Finset.range j, r i) * k := by
    induction j with
    | zero => simp [series,Pulse.empty]
    | succ j ih =>
      rw [series,Pulse.length_then,Finset.sum_range_succ,Nat.add_mul]
      exact Nat.add_le_add (ih _) (one j hj)
  exact partialSum _ _

theorem error_eq (A : ∀ i : ℕ, i < n → Pulse q) {r : ℕ → ℕ} {e : ℝ}
    (one : ∀ i (hi : i < n), (A i hi).err = r i * e) :
    (all A).err = (↑(∑ i ∈ Finset.range n, r i) : ℝ) * e := by
  have partialSum (j : ℕ) (hj : j ≤ n) :
      (series A j hj).err = (↑(∑ i ∈ Finset.range j, r i) : ℝ) * e := by
    induction j with
    | zero => simp [series,Pulse.empty]
    | succ j ih => rw [series,Pulse.err_then,Finset.sum_range_succ,Nat.cast_add,add_mul,ih,one]
  exact partialSum _ _

end Fourier.Staircase.Profile
