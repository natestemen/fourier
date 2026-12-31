import Fourier.StaircaseEndWrite

/-!
# Charging and erasing both banks of a strip record

The depleted stock needs the lower value twice, so the second pass
uses the same physical destinations with the other boundary test.
Previously emitted letters bypass both passes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Words
open RectangleSchedule Sweep Strip CliffordT Peel Young Young.StripSeed Finset

variable {N p t b q k u : ℕ} {A B : YoungDiagram}
    (P : Words N p t b q u) (s : Orientation) (a : Pairs b q k)
    (high bank : Bool)

def line := Factor.run fun j => P.write s a high bank j

def record (done : Bool) :=
  P.line s a false false ++ P.line s a (!done) true ++ P.paint (Record.mode s)

theorem line_cost :
    (P.line s a high bank).length ≤ Track.cap b*((3*k+1)*scalar N p u) := by
  refine (Factor.run_price _ (fun _ => (3*k+1)*scalar N p u)
    (fun _ => P.write_cost _ _ _ _ _)).trans (by simp)

theorem record_cost (done : Bool) (r : ℕ) (pos : 0 < r) (le : k ≤ r) :
    (P.record s a done).length ≤ r*(8*u*unit N p b) := by
  have two : 1 ≤ sizeBits N+p := by
    have : 2 ≤ sizeBits N := Nat.le_add_right _ _
    omega
  have g : scalar N p u ≤ u*(sizeBits N+p)^6 :=
    Nat.mul_le_mul_left _ (Nat.pow_le_pow_right two (by decide : 2 ≤ 6))
  have f : Track.cap b*((3*k+1)*scalar N p u) ≤
      Track.cap b*(4*r*(u*(sizeBits N+p)^6)) :=
    Nat.mul_le_mul_left _ (Nat.mul_le_mul (by omega) g)
  rw [record,List.length_append,List.length_append]
  refine (Nat.add_le_add (Nat.add_le_add ((P.line_cost _ _ _ _).trans f)
    ((P.line_cost _ _ _ _).trans f)) ((P.paint_cost _).trans g)).trans ?_
  have z := Nat.le_mul_of_pos_left (u*(sizeBits N+p)^6) (show 0 < 8*r by omega)
  apply le_trans (Nat.add_le_add_left z _)
  rw [unit,Track.cap]
  exact le_of_eq (by ring)

variable {s} (tag : Bits q) (w : page N p t b) (mode : Bits 2) (X : Board N b)
    (v : Valid s A B) (fit : B.card ≤ b) (cap : #(B.cells \ A.cells) ≤ k)
    (bound : k ≤ b)
    (streamed : stream s a tag = array (k := k) s A B)

def fields (N b : ℕ) (F : Finset Cell) (high : Bool) :=
  fun j : Fin (Track.cap b) => encode N (goal F b high j)

def upto (G : Fin (Track.cap b) → Bits (2+sizeBits N+1)) (m : ℕ) : Board N b :=
  Function.update X bank (fun i => if i.val < m then G i else X bank i)

theorem upto_succ (G : Fin (Track.cap b) → Bits (2+sizeBits N+1)) (i : Fin (Track.cap b)) :
    set (upto bank X G i.val) bank i (G i) = upto bank X G (i.val+1) := by
  funext u j
  by_cases e : u = bank
  · subst u
    by_cases h : j = i
    · subst j
      simp [set,upto]
    · simp only [set,upto,Function.update_self,Function.update_of_ne h]
      split_ifs <;> first | rfl | omega
  · simp only [set,upto,Function.update_of_ne e]

include streamed bound v cap fit in
theorem line_at (free : ∀ j, X bank j = blank _) :
    eval (P.line s a high bank) (frame tag w mode X 0) =
      frame tag w mode (Function.update X bank (fields N b (cells s A B) high)) 0 := by
  let G := fields N b (cells s A B) high
  let stage := fun m => frame tag w mode (upto bank X G m) 0
  have first : stage 0 = frame tag w mode X 0 := by simp [stage,upto]
  have last : stage (Track.cap b) = frame tag w mode (Function.update X bank G) 0 := by
    simp [stage,upto]
  rw [← first,← last]
  apply Factor.run_at _ stage
  intro i
  dsimp only [stage]
  rw [← upto_succ]
  exact P.write_at a high bank i tag w mode _ v fit cap bound streamed
    (by simp only [upto,Function.update_self,lt_self_iff_false,if_false];exact free _)

theorem boards (large : b ≤ 2*N) (done : Bool) :
    let D := LocalRows.compact v fit large p t
    Function.update (Function.update (emptyBoard N b) false
      (fields N b (cells s A B) false)) true (fields N b (cells s A B) (!done)) =
        sideBank (if done then D.exhausted else D) := by
  unfold cells
  rw [LocalRows.changes]
  funext bank
  cases bank <;> cases done <;> simp [sideBank] <;> rfl

include streamed bound v cap fit in
theorem record_at (large : b ≤ 2*N) (done : Bool) :
    let D := LocalRows.compact v fit large p t
    eval (P.record s a done) (neutral tag w) =
      Tape.frame (if done then D.exhausted else D) tag s w := by
  dsimp only
  rw [← blank_frame,record,eval_append,eval_append,
    P.line_at a false false tag w _ _ v fit cap bound streamed (fun _ => rfl),
    P.line_at a (!done) true tag w _ _ v fit cap bound streamed (fun _ => rfl),
    boards v fit large done,P.paint_ok,full_frame]

end Fourier.Staircase.Profile.EdgeScan.Words
