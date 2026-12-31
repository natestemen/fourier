import Fourier.StaircaseActiveRates

/-!
# One public open array

The word is independent of the panel family and its labels. In
particular a single word works on a superposition of both orientations,
all bank lengths and all shape endpoints.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Budget Sweep Port CliffordT Primary RectangleSchedule.Geometry

variable {ι : Type} [Fintype ι] {m N p r j b u d c q : ℕ} (K : Synthesis.Routine)
    (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)

abbrev total (N p r m u d c q : ℕ) :=
  Prefix.full m (Lists.count N p r m) c q (d+1) (scratch N p r m u)

def program (d c q : ℕ) :=
  let J := (adapter small pos ops).arithmetic c q d (scratch N p r m u)
  let L := Lists.labels small K (format small p r)
  let size := (adapter small pos ops).small c q d (scratch N p r m u) (budget small pos ops)
  (J.built L size).board.adapters.program (Lists.processor small K (format small p r))

def walk (d c q : ℕ) : Circuit (total N p r m u d c q) :=
  Array.emit (program K small pos ops d c q) (Array.order c q)

theorem per_slot (poly : r ≤ (N+1)^j) :
    ∀ s ∈ Array.order c q, (program K small pos ops d c q s).length ≤
      ambient m*(Padding.gateRate (kernelGate K j) (35988*u) (kernelWire j)*(sizeBits N+p)^7) :=
  ((adapter small pos ops).arithmetic c q d (scratch N p r m u)).total_gates
    (Lists.labels small K (format small p r))
    ((adapter small pos ops).small c q d (scratch N p r m u) (budget small pos ops))
    small pos (processor_space K small pos poly) (processor_cost K small pos poly _)

theorem gates (big : M ≤ b) (wide : b ≤ m) (poly : r ≤ (N+1)^j) :
    (walk K small pos ops d (Exchange.slots b m) (steps b m)).length ≤
      10*b*(ambient m*(Padding.gateRate (kernelGate K j) (35988*u) (kernelWire j)*
        (sizeBits N+p)^7)) := by
  apply (Array.emit_length (per_slot K small pos ops poly)).trans
  apply Nat.mul_le_mul_right
  rw [Array.order_length,Nat.mul_assoc]
  exact (Nat.mul_le_mul_left 2 (bits_fit big wide)).trans_eq (by ring)

variable (z : ι ↪ Bits d) (P : ι → Panel m c q)

def grid :
    Grid ι c q (Lists.processor small K (format small p r))
      (Prefix.size m c (d+1) (scratch N p r m u)+file m c q)
      (Board.price m (Lists.count N p r m)
        (Guard.budget m (Lists.count N p r m) (jobLimit m N p (35988*u))))
      (program K small pos ops d c q) :=
  (adapter small pos ops).grid (Lists.labels small K (format small p r)) z P
    (35988*u) (budget small pos ops) (correct pos small _ (normal small) ops K)

abbrev Source (P : ι → Panel m c q) := Family (fun i => (P i).beginAt)
abbrev Target (P : ι → Panel m c q) := Family (fun i => (P i).finish)

def transform (P : ι → Panel m c q) (x : Source P) : Target P :=
  fun i => rectangle (P i).signs (x i)

def inverse (P : ι → Panel m c q) (y : Target P) : Source P :=
  fun i => (rectangle (P i).signs).symm (y i)

theorem action (x : Source P) :
    dist (eval (walk K small pos ops d c q) (code (grid K small pos ops z P).left x))
      (code (grid K small pos ops z P).right (transform P x)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖code (grid K small pos ops z P).left x‖ :=
  (grid K small pos ops z P).error x

theorem undo (y : Target P) :
    dist (eval (reverse (walk K small pos ops d c q)) (code (grid K small pos ops z P).right y))
      (code (grid K small pos ops z P).left (inverse P y)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖code (grid K small pos ops z P).right y‖ :=
  (grid K small pos ops z P).backward y

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
