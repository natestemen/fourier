import Fourier.StaircaseEndQuery

/-!
# Contract for a standard unsigned arithmetic compiler

The arithmetic input consists of arbitrary bits. A straight-line
calculation can read a slice, introduce a bounded literal, use ordinary
unsigned operations, compare and select, and save a computed word for
fan-out. Additions and products have explicit no-overflow obligations.
Subtraction saturates at zero. The instruction charge is the sum over
the subexpressions, including both arms of a selection. Only a saved
word can be reused for free.

The compiler parameter below concerns two arbitrary arithmetic outputs.
It contains no diagram, run-list, rank search, or frontier operation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Unsigned
open CliffordT CliffordT.Boolean

abbrev Scalar (n : ℕ) := Bits n → ℕ
abbrev Scope (n : ℕ) := Set (Scalar n)

inductive Build {n : ℕ} (w : ℕ) : Scope n → Scalar n → ℕ → Prop
  | saved {s f} (mem : f ∈ s) : Build w s f 0
  | load {s d} (le : d ≤ w) (j : Fin d → Fin n) :
      Build w s (fun x => Compare.value (x ∘ j)) 0
  | literal {s} (k : ℕ) (fit : k < 2^w) : Build w s (fun _ => k) 1
  | add {s f g i j} (a : Build w s f i) (b : Build w s g j)
      (fit : ∀ x, f x + g x < 2^w) : Build w s (fun x => f x + g x) (i+j+1)
  | mul {s f g i j} (a : Build w s f i) (b : Build w s g j)
      (fit : ∀ x, f x * g x < 2^w) : Build w s (fun x => f x * g x) (i+j+1)
  | sub {s f g i j} (a : Build w s f i) (b : Build w s g j) :
      Build w s (fun x => f x - g x) (i+j+1)
  | lower {s f g i j} (a : Build w s f i) (b : Build w s g j) :
      Build w s (fun x => min (f x) (g x)) (i+j+1)
  | choose {s a b f g i j k l} (u : Build w s a i) (v : Build w s b j)
      (yes : Build w s f k) (no : Build w s g l) :
      Build w s (fun x => if a x < b x then f x else g x) (i+j+k+l+1)
  | bind {s f g i j} (u : Build w s f i) (v : Build w (insert f s) g j) :
      Build w s g (i+j)
  | weaken {s f i j} (u : Build w s f i) (le : i ≤ j) : Build w s f j

/-- Quadratic bit cost per unsigned word instruction, including literals,
with truncation of the two output words to their requested widths. -/
def Compiler (c : ℕ) : Prop :=
  ∀ {n w d i j : ℕ} {f g : Scalar n}, 0 < n → 0 < w → d ≤ w →
    Build w ∅ f i → Build w ∅ g j →
    ∃ A : Job n (d+d), A.size ≤ c*(i+j+1)*w^2 ∧
      ∀ x, A.program.answer A.output x = Fin.append (Digit.binary d (f x)) (Digit.binary d (g x))

namespace Build
variable {n w k : ℕ} {s : Scope n}

theorem sum {α : Type} (t : Finset α) (f : α → Scalar n)
    (part : ∀ a, Build w s (f a) k) (fit : ∀ x, (∑ a ∈ t, f a x) < 2^w) :
    Build w s (fun x => ∑ a ∈ t, f a x) (1+t.card*(k+1)) := by
  induction t using Finset.induction_on with
  | empty =>
    simp only [Finset.sum_empty,Finset.card_empty,zero_mul,Nat.add_zero]
    exact literal _ (Nat.two_pow_pos _)
  | @insert a t h ih =>
    simp only [Finset.sum_insert h,Finset.card_insert_of_notMem h] at fit ⊢
    have ih' := ih (fun x => lt_of_le_of_lt (Nat.le_add_left _ _) (fit x))
    exact (add (part a) ih' fit).weaken (by rw [Nat.succ_mul];omega)

end Build
end Fourier.Staircase.Profile.EdgeScan.Unsigned
