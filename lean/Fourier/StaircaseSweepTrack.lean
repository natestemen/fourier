import Fourier.StaircaseSweepContents

/-!
# The public strip circuit at each transition of a bounded chain

On a chain of possibly empty strips, each step receives its reserved
line width independently of the hits. The coordinate and corner bounds
below are determined by the same allocation as the mixed cells.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open CliffordT CliffordT.Synthesis Strip Contents Young Young.StripSeed Peel
open RectangleSchedule RectangleSchedule.Geometry

structure Track (b : ℕ) (g : Geometry) (F : ℕ → YoungDiagram) (n : ℕ)
    (reserved : ℕ → ℕ) : Prop where
  valid : ∀ i < n, Valid (g.sign (.row i)) (F i) (F (i+1))
  size : ∀ i ≤ n, (F i).card ≤ b
  active : ∀ i < n, (F (i+1)).card - (F i).card ≤ reserved i
  publicWidth : ∀ i < n, reserved i ≤ b

namespace Track
variable {b n N p t i q : ℕ} {F : ℕ → YoungDiagram} {g : Geometry} {reserved : ℕ → ℕ}
    (C : Track b g F n reserved) (hi : i < n)

abbrev cap (b : ℕ) := Nat.sqrt (2*b)
abbrev portion (F : ℕ → YoungDiagram) (i : ℕ) := (F (i+1)).card - (F i).card

theorem len (C : Track b g F n reserved) (hi : i < n) :
    (F (i+1)).card = (F i).card + portion F i :=
  (Nat.add_sub_of_le (size_le (C.valid i hi).le)).symm

include C hi in
theorem space : (F i).card + reserved i ≤ 2*b := by
  rw [two_mul]
  exact Nat.add_le_add (C.size i hi.le) (C.publicWidth i hi)

variable (large : b ≤ 2*N) (p t : ℕ)

include C hi large in
theorem fits : b + (F (i+1)).card + cap b < 2^(allocation N p t b).d :=
  (Nat.add_le_add_right (Nat.add_le_add_left (C.size _ hi) b) _).trans_lt
    (Word.room large)

include C hi in
theorem sized : Diagram.count (g.sign (.row i)) (F (i+1)) ≤ cap b :=
  (Diagram.capacity _ _).trans (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left _ (C.size _ hi)))

def stock := Diagram.stock (C.valid i hi) b (C.size _ hi) (allocation N p t b)
  (show cap b < (allocation N p t b).K from Nat.lt_succ_self _) (C.fits hi large p t).le

variable (bits : Bits q) (K : Routine)

def port (D : Stock (allocation N p t b) (cap b)) {j : ℕ} (x : Fill (F j) → ℂ) :=
  Word.encode D bits (g.sign (.row i)) (2*b) b x

def step :=
  Tape.ideal (allocation N p t b) q (cap b) (Nat.le_succ _) (Word.slots (C.space hi))

def gates :=
  Tape.circuit (allocation N p t b) q (cap b) K (Nat.le_succ _) (Word.slots (C.space hi))

include K in
theorem tick :
    let D := C.stock hi large p t
    C.step (q := q) hi p t (N := N) (port (i := i) (g := g) (F := F) p t bits D
      (j := i) (g.rowWave F i)) =
      port (i := i) (g := g) (F := F) p t bits D.exhausted (j := i+1) (g.rowWave F (i+1)) :=
  Word.wave (κ := ⟨F i,rfl⟩) (ν := ⟨F (i+1),rfl⟩) (C.len hi) b (C.size _ hi)
    (Nat.lt_succ_self _) (C.fits hi large p t) bits (C.space hi) (C.active i hi)
    g F (C.valid i hi) rfl rfl (C.sized hi) K

include K in
theorem rooted (z : Root) :
    let D := C.stock hi large p t
    C.step (q := q) hi p t (N := N) (port (i := i) (g := g) (F := F) p t bits D
      (j := i) (g.chainAmp F i z)) =
      port (i := i) (g := g) (F := F) p t bits D.exhausted (j := i+1) (g.chainAmp F (i+1) z) := by
  have low (j : ℕ) (hj : j ≤ i) : (F 0).card ≤ (F j).card := by
    induction j with
    | zero => rfl
    | succ j ih => exact (ih (by omega)).trans (size_le (C.valid j (by omega)).le)
  exact Word.rooted (κ := ⟨F i,rfl⟩) (ν := ⟨F (i+1),rfl⟩) (C.len hi) b (C.size _ hi)
    (Nat.lt_succ_self _) (C.fits hi large p t) bits (C.space hi) (C.active i hi)
    g F (C.valid i hi) rfl rfl (C.sized hi) K z (low _ le_rfl)

theorem close : Switch.Close (C.gates (q := q) hi p t K (N := N))
    (C.step (q := q) hi p t (N := N))
    (reserved i * tol (allocation N p t b).r) :=
  Tape.accuracy _ _ _ _ _ _

end Track
end Fourier.Staircase.Sweep
