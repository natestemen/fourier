import Fourier.StaircaseExchangeBundle

/-!
# Error of one fixed list on a family of typed paths

Each successive layout can differ from both endpoint layouts. The
error proof moves one ideal cut at a time through the physical list.
The ideal state is always the one obtained by the signed layers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun
open CliffordT

variable {ι : Type} [Fintype ι] {U V : ι → Frame} {n m t N p r : ℕ}
    {xs : List Array.Slot} {s : Array.Slot}

abbrev Lines (m : ℕ) (U : ι → Frame) (xs : List Array.Slot) (V : ι → Frame) :=
  ∀ i, Trail m (U i) xs (V i)

namespace Lines

def run (A : Lines m U xs V) (x : Family U) : Family V := fun i => (A i).run (x i)

theorem preserve (A : Lines m U xs V) (E : Layout U n) (F : Layout V n) (x : Family U) :
    ‖code F (A.run x)‖ = ‖code E x‖ := by
  apply norm_of_sq (norm_nonneg _) (norm_nonneg _)
  rw [measure,measure]
  exact Finset.sum_congr rfl (fun i _ => (A i).preserve _)

variable (A : Lines m U (s::xs) V)

def mid (i : ι) := (A i).mid
def head : Row m U A.mid := fun i => (A i).head
def tail : Lines m A.mid xs V := fun i => (A i).tail

omit [Fintype ι] in
theorem next (x : Family U) : A.run x = A.tail.run (A.head.step x) :=
  funext fun i => (A i).next _

end Lines

abbrev CellSpec (ι : Type) (m n : ℕ) :=
  ∀ {U V : ι → Frame}, Row m U V → Layout U n → Layout V n → Circuit n → Prop

def Chain (R : CellSpec ι m n) (w : Array.Slot → Circuit n) :
    {xs : List Array.Slot} → {U V : ι → Frame} → Lines m U xs V → Layout U n → Layout V n → Prop
  | [], _, _, A, E, F => ∀ x, code E x = code F (A.run x)
  | s::_, _, _, A, E, F => ∃ J : Layout A.mid n, R A.head E J (w s) ∧ Chain R w A.tail J F

namespace Chain
variable {R : CellSpec ι m n} {w : Array.Slot → Circuit n}
    {A : Lines m U xs V} {E : Layout U n} {F : Layout V n} {δ : ℝ} {k : ℕ}

theorem error (chain : Chain R w A E F)
    (cell : ∀ {C D} {T : Row m C D} {J H g}, R T J H g → ∀ x,
      dist (eval g (code J x)) (code H (T.step x)) ≤ δ*‖code J x‖)
    (x : Family U) :
    dist (eval (Array.emit w xs) (code E x)) (code F (A.run x)) ≤ (xs.length*δ)*‖code E x‖ := by
  induction xs generalizing U with
  | nil =>
    rw [Chain] at chain
    simp [Array.emit,eval_nil,chain x]
  | cons s xs ih =>
    rw [Chain] at chain
    obtain ⟨J,part,rest⟩ := chain
    rw [Array.emit,List.flatMap_cons,← Array.emit,eval_append,A.next]
    refine (dist_triangle _ (eval (Array.emit w xs) (code J (A.head.step x))) _).trans ?_
    rw [(eval _).isometry.dist_eq]
    refine (add_le_add (cell part x) (ih rest (A.head.step x))).trans_eq ?_
    rw [A.head.preserve E J,List.length_cons,Nat.cast_add,Nat.cast_one];ring

theorem price (chain : Chain R w A E F)
    (cell : ∀ {C D} {T : Row m C D} {J H g}, R T J H g → g.length ≤ k) :
    ∀ s ∈ xs, (w s).length ≤ k := by
  induction xs generalizing U with
  | nil => simp
  | cons s xs ih =>
    rw [Chain] at chain
    obtain ⟨J,part,rest⟩ := chain
    intro i hi
    rcases List.mem_cons.mp hi with rfl | hi
    · exact cell part
    · exact ih rest i hi

end Chain
end Fourier.Staircase.Exchange.OpenRun
