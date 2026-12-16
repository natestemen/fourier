import Fourier.BenesSchedule

/-!
# Counts for the ideal permutation network

A primitive here means one adjacent slot or one complete stable
panel call. Its eventual synthesis costs are separate. Gather
needs at most n−1 primitives for n positive. The whole network
uses at most 3n times the number of binary bisection levels.
-/

noncomputable section
namespace Fourier.Benes
open Young

variable {N a n : ℕ}

def Program.primitives : Program N → ℕ
  | .empty => 0
  | .gate _ => 1
  | .seq p q => p.primitives + q.primitives
  | .call _ p => p.primitives

theorem Program.adj_primitives (p : Program N) : p.adj.primitives = p.primitives := by
  induction p <;> simp_all [Program.adj,primitives,Nat.add_comm]

theorem bank_primitives (fit : a+n ≤ N) (c : Fin n → Bool) (j : ℕ) (hj : j ≤ n/2) :
    (bankAt a fit c j).primitives = j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [bankAt,dif_pos (show j < n/2 from hj),Program.primitives,ih (by omega)]
    rfl

theorem gather_primitives (fit : a+n ≤ N) :
    (gatherAt a n fit).primitives ≤ n-1 := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [gatherAt,Program.primitives]
    split
    · rw [leafAt]
      split <;> rw [Program.primitives] <;> omega
    · have b := ih (split n) (by unfold split;omega) (a := a) (by unfold split;omega)
      have c := ih (backWidth n) (by unfold backWidth split;omega) (a := a+split n)
        (by unfold backWidth split;omega)
      simp only [Program.primitives,exchangeAt]
      have widths : split n + backWidth n = n := by unfold backWidth split;omega
      have pos : 0 < split n ∧ 0 < backWidth n := by unfold backWidth split;omega
      omega

theorem action_primitives (g : GroupN n) (fit : a+n ≤ N) :
    (actionAt a fit g).primitives ≤ 3*n*Nat.clog 2 n := by
  induction n using Nat.strong_induction_on generalizing a with
  | h n ih =>
    rw [actionAt]
    split
    · exact Nat.zero_le _
    rw [Program.primitives]
    split
    · exact Nat.zero_le _
    · rename_i big
      have hi := ih ((n+1)/2) (by omega) (a := a) (upperChild g) (by omega)
      have lo := ih (n/2) (by omega) (a := a+(n+1)/2) (lowerChild g) (by omega)
      have order := Nat.clog_monotone 2 (show n/2 ≤ (n+1)/2 by omega)
      have depth := Nat.clog_of_two_le (by decide : 1 < 2) (not_lt.mp big)
      rw [show n+2-1 = n+1 by omega] at depth
      have sum := Nat.add_le_add hi (lo.trans (Nat.mul_le_mul_left _ order))
      rw [← Nat.add_mul,← Nat.mul_add,show (n+1)/2+n/2 = n by omega] at sum
      simp only [assembly,Program.primitives,Program.adj_primitives,
        bank_primitives fit _ _ le_rfl]
      rw [depth,Nat.mul_add,Nat.mul_one]
      have main := gather_primitives fit
      omega

end Fourier.Benes
