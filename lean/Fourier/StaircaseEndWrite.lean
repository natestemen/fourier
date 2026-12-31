import Fourier.StaircaseEndRegisters

/-!
# Reusing one cursor for an arbitrary-length strip

For one destination word, scan the full edge. Deposit the value when
the matching boundary appears, otherwise fill the padding after the
pass. Undo just the cursor increments in reverse order. No copy of a
boundary flag or a prefix count survives.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Words
open RectangleSchedule Sweep Strip CliffordT Peel Young Young.StripSeed Finset

variable {N p t b q k u : ℕ} {s : Orientation} {A B : YoungDiagram}
    (P : Words N p t b q u) (s : Orientation) (a : Pairs b q k)
    (high bank : Bool) (j : Fin (Track.cap b))

def tally := Factor.run fun i => P.advance (window s a (prev s high) i)

def pass := Factor.run fun i =>
  let D := window s a (prev s high) i
  P.deposit D high bank j ++ P.advance D

def write :=
  P.pass s a high bank j ++ P.pad bank j ++ reverse (P.tally s a high)

theorem tally_cost : (P.tally s a high).length ≤ k * scalar N p u := by
  apply (Factor.run_price _ (fun _ => scalar N p u) (fun _ => P.advance_cost _)).trans
  simp

theorem pass_cost : (P.pass s a high bank j).length ≤ k * (2*scalar N p u) := by
  refine (Factor.run_price _ (fun _ => 2*scalar N p u) (fun _ => ?_)).trans (by simp)
  rw [List.length_append,two_mul]
  exact Nat.add_le_add (P.deposit_cost _ _ _ _) (P.advance_cost _)

theorem write_cost : (P.write s a high bank j).length ≤ (3*k+1)*scalar N p u := by
  rw [write,List.length_append,List.length_append,reverse_length]
  exact (Nat.add_le_add (Nat.add_le_add (P.pass_cost _ _ _ _ _) (P.pad_cost _ _))
    (P.tally_cost _ _ _)).trans_eq (by ring)

variable {s} (tag : Bits q) (w : page N p t b) (mode : Bits 2) (X : Board N b)
    (v : Valid s A B) (fit : B.card ≤ b) (cap : #(B.cells \ A.cells) ≤ k)
    (bound : k ≤ b)
    (streamed : stream s a tag = array (k := k) s A B)

local notation "V" => array (k := k) s A B
local notation "R" => count V (prev s high)
local notation "G" => encode N (goal (cells s A B) b high j)

include streamed bound in
theorem tally_at :
    eval (P.tally s a high) (frame tag w mode X 0) = frame tag w mode X (R k) := by
  conv_lhs => rw [← count_zero V (prev s high)]
  apply Factor.run_at _ (fun m => frame tag w mode X (R m))
  intro i
  rw [P.advance_ok _ _ _ _ _ _ ((count_bound _ _ _).trans bound),count_succ,trigger,streamed]

def ready (X : Board N b) (bank : Bool) (j : Fin (Track.cap b))
    (z : Bits (2+sizeBits N+1)) (c : ℕ) :=
  if j.val < c then set X bank j z else X

theorem ready_start (z : Bits (2+sizeBits N+1)) : ready X bank j z 0 = X := by simp [ready]

include streamed bound v cap in
theorem pass_at (free : X bank j = blank _) :
    eval (P.pass s a high bank j) (frame tag w mode X 0) =
      frame tag w mode (ready X bank j G (R k)) (R k) := by
  let stage := fun m => frame tag w mode (ready X bank j G (R m)) (R m)
  have first : stage 0 = frame tag w mode X 0 := by simp only [stage,count_zero,ready_start]
  rw [← first]
  apply Factor.run_at _ stage
  intro i
  let D := window s a (prev s high) i
  have len : R i.val ≤ b := (count_bound _ _ _).trans bound
  have live : D.enabled tag ↔ mark V (prev s high) i := by unfold D; rw [trigger,streamed]
  have dest : D.enabled tag ∧ R i.val = j.val →
      ready X bank j G (R i.val) bank j = blank _ := by
    rintro ⟨_,eq⟩
    simpa only [ready,eq,lt_self_iff_false,if_false] using free
  have deposit :
      (if D.enabled tag ∧ R i.val = j.val then
        set (ready X bank j G (R i.val)) bank j (encode N (value b high (D.read tag)))
      else ready X bank j G (R i.val)) = ready X bank j G (R (i.val+1)) := by
    rw [count_succ]
    by_cases flag : mark V (prev s high) i
    · rw [if_pos flag]
      by_cases e : R i.val = j.val
      · have val : value b high (D.read tag) = goal (cells s A B) b high j := by
          unfold D
          rw [read,streamed,hit v cap flag j e]
        rw [if_pos ⟨live.mpr flag,e⟩,val,e,ready,if_neg (lt_irrefl _),ready,
          if_pos (Nat.lt_succ_self _)]
      · rw [if_neg (fun h => e h.2),ready,ready]
        split_ifs <;> first | rfl | omega
    · rw [if_neg flag,if_neg (fun h => flag (live.mp h.1)),Nat.add_zero (R i.val)]
  dsimp only [stage]
  rw [eval_append,P.deposit_ok _ _ _ _ _ _ _ _ _ len dest,deposit,
    P.advance_ok _ _ _ _ _ _ len,live,← count_succ]

include streamed bound v cap fit in
theorem write_at (free : X bank j = blank _) :
    eval (P.write s a high bank j) (frame tag w mode X 0) =
      frame tag w mode (set X bank j G) 0 := by
  have len : R k ≤ b := (count_bound _ _ _).trans bound
  have dest : R k ≤ j.val → ready X bank j G (R k) bank j = blank _ := by
    intro e
    rw [ready,if_neg e.not_gt]
    exact free
  have pad :
      (if R k ≤ j.val then set (ready X bank j G (R k)) bank j (encode N (spare b j.val))
        else ready X bank j G (R k)) = set X bank j G := by
    by_cases e : R k ≤ j.val
    · rw [if_pos e,ready,if_neg e.not_gt,miss v cap fit j e]
    · rw [if_neg e,ready,if_pos (lt_of_not_ge e)]
  rw [write,eval_append,eval_append,P.pass_at _ _ _ _ _ _ _ _ v cap bound streamed free,
    P.pad_ok _ _ _ _ _ _ _ len dest,pad,eval_reverse,← P.tally_at _ _ _ _ _ _ bound streamed]
  exact (eval _).symm_apply_apply _

end Fourier.Staircase.Profile.EdgeScan.Words
