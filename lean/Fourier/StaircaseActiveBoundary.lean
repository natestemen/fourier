import Fourier.StaircaseActiveWalk

/-!
# What is left in the register at the ends of an open walk

The endpoint descriptions do not refer to any compiler or gate
synthesis. In particular both the processor and the saved Boolean
computation are blank. The only shape coordinates still stored are
the public padded frontier and the right endpoint header.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Exterior.Batch Budget Sweep Port CliffordT Primary RectangleSchedule RectangleSchedule.Geometry

variable {ι : Type} [Fintype ι] {m N p r u d c q : ℕ}

section Labels
variable (N p r u : ℕ) (z : ι ↪ Bits d) (P : ι → Panel m c q)

def first (i : ι) (x : (P i).beginAt.Key) : Bits (total N p r m u d c q) :=
  Padding.start (Lists.count N p r m) (banks (P i)) q m (initial (2*c) q) (Array.order c q)
    (Prefix.inject (tagged z P) P (scratch N p r m u) i) x

def last (i : ι) (x : (P i).finish.Key) : Bits (total N p r m u d c q) :=
  Padding.start (Lists.count N p r m) (banks (P i)) q m (finalPath (2*c) q) []
    (Prefix.inject (tagged z P) P (scratch N p r m u) i) x

def input (x : Source P) :=
  ∑ i, ∑ j, x i j • ket (first N p r u z P i j)

def output (y : Target P) :=
  ∑ i, ∑ j, y i j • ket (last N p r u z P i j)

end Labels

variable (K : Synthesis.Routine) (small : m ≤ 2*N) (pos : 0 < m) (ops : Ops N p r m u)
    (z : ι ↪ Bits d) (P : ι → Panel m c q)

theorem at_first (i : ι) (j : (P i).beginAt.Key) :
    (grid K small pos ops z P).left ⟨i,j⟩ = first N p r u z P i j := by
  dsimp only [grid, Adapter.grid, Arithmetic.grid, Arithmetic.compile, Guard.grid,
    Board.compile, Padding.grid, layout, together, header, first, Padding.start, string,
    Function.Embedding.coeFn_mk,scratch, Layout, Labels]
  rfl

theorem at_last (i : ι) (j : (P i).finish.Key) :
    (grid K small pos ops z P).right ⟨i,j⟩ = last N p r u z P i j := by
  dsimp only [grid, Adapter.grid, Arithmetic.grid, Arithmetic.compile, Guard.grid,
    Board.compile, Padding.grid, layout, together, header, last, Padding.start, string,
    Function.Embedding.coeFn_mk,scratch, Layout, Labels]
  rfl

theorem start (x : Source P) :
    code (grid K small pos ops z P).left x = input N p r u z P x := by
  rw [code_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
    congrArg (fun t => x i j • ket t) (at_first K small pos ops z P i j)

theorem finish (y : Target P) :
    code (grid K small pos ops z P).right y = output N p r u z P y := by
  rw [code_sum]
  exact Finset.sum_congr rfl fun i _ => Finset.sum_congr rfl fun j _ =>
    congrArg (fun t => y i j • ket t) (at_last K small pos ops z P i j)

theorem forward (x : Source P) :
    dist (eval (walk K small pos ops d c q) (input N p r u z P x))
      (output N p r u z P (transform P x)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖input N p r u z P x‖ := by
  rw [← start K small pos ops,← finish K small pos ops]
  exact action K small pos ops z P x

theorem backward (y : Target P) :
    dist (eval (reverse (walk K small pos ops d c q)) (output N p r u z P y))
      (input N p r u z P (inverse P y)) ≤
      ((2*(c*q) : ℕ) : ℝ)*tol (localBits N p r)*‖output N p r u z P y‖ := by
  rw [← start K small pos ops,← finish K small pos ops]
  exact undo K small pos ops z P y

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
