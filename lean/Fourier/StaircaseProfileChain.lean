import Fourier.StaircaseProfileOne
import Fourier.StaircaseProfileSeries
import Fourier.StaircaseSweepRoots

/-!
# A whole signed chain using one mutable corner record

There are exactly as many firing positions as reserved letters.
The stock is empty between consecutive lines, including lines with
zero active letters.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Synthesis Sweep Peel Young Young.StripSeed RectangleSchedule
open RectangleSchedule.Geometry Contents

variable {N p t b q h n : ℕ} {r : ℕ → ℕ} {F : ℕ → YoungDiagram} {g : Geometry}

def Slots.final (L : Slots n h r) (C : Track b g F n r)
    {D : YoungDiagram} (e : F n = D) {d : ℕ} (w : Tape.words h d) (U : Fill D) :=
  L.ink C w n le_rfl (e.symm ▸ U)

namespace Trays
variable (T : Trays N p t b q h n) (K : Routine) (L : Slots n h r)
    {C : Track b g F n r}

def chain := all (T.line K L)
def Priced (T : Trays N p t b q h n) (r : ℕ → ℕ) (k : ℕ) :=
  ∀ i (hi : i < n), T.tagCost i hi ≤ r i * k

theorem chain_cost {k : ℕ} (paid : T.Priced r k) :
    (T.chain K L).gates.length ≤ (∑ i ∈ Finset.range n, r i) *
      (k + Step.cost (allocation N p t b) K) := by
  refine length_bound _ (r := r) (fun i hi => ?_)
  rw [Nat.mul_add]
  exact (T.line_cost K L i hi).trans (Nat.add_le_add_right (paid i hi) _)

theorem chain_error :
    (T.chain K L).err = (↑(∑ i ∈ Finset.range n, r i) : ℝ) * tol (allocation N p t b).r :=
  error_eq _ (r := r) (T.line_error K L)

variable {T L} {tag : Bits q} {large : b ≤ 2*N} (write : T.Writes large tag C)
    {w : Tape.words h (allocation N p t b).d} (clean : L.Clear w)
    {R : YoungDiagram} (root : Fill R) (first : F 0 = R)

include first in
private theorem start :
    history L C tag w (singleRoot root) 0 (Nat.zero_le _) =
      (neutral tag w : State (space N p t b q h)) := by
  subst R
  have h := initial_root g F root
  rw [history]
  simp only [show ∀ T : Fill (F 0), g.chainAmp F 0 (singleRoot root) T = (Pi.single root 1 : Fill (F 0) → ℂ) T from fun T => congrFun h T, Pi.single_apply]
  simp [sample,Slots.ink]

include write clean first in
theorem prepare {D : YoungDiagram} (endAt : F n = D) :
    (T.chain K L).exactOp (neutral tag w) =
      ∑ U : Fill D, g.chainAmp F n (singleRoot root) U •
        neutral tag (L.final C endAt w U) := by
  subst D
  have run (i : ℕ) (hi : i ≤ n) :
      (series (T.line K L) i hi).exactOp (neutral tag w) =
        history L C tag w (singleRoot root) i hi := by
    induction i with
    | zero =>
      rw [series,Pulse.empty_at]
      exact (start root first).symm
    | succ i ih =>
      rw [series,Pulse.step,ih]
      exact next K write clean _ hi
  exact run n le_rfl

end Trays
end Fourier.Staircase.Profile
