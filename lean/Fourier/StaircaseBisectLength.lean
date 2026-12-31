import Fourier.StaircaseBisectPlan

/-!
# Sharing one precision between exchanges and bisections

Even after replacing all nested panels by adjacent moves, a bisection
on b letters takes at most b² switches. The gather is a stable parity
sort. The exact count distinguishes the singleton of an odd length.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open Young Benes Switch.Bank
variable {N r a b : ℕ}

def cost : Benes.Program N → ℕ
  | .empty => 0
  | .gate (.adjacent _) => 1
  | .gate (.panel _ x y _ _) => x*y
  | .seq l t => cost l + cost t
  | .call _ t => cost t

theorem cost_adj (p : Benes.Program N) : cost p.adj = cost p := by
  induction p with
  | gate g => cases g <;> rfl
  | _ => simp_all [Program.adj,cost,Nat.add_comm]

theorem flat_cost (ref : ℕ → Fin r) (p : Benes.Program N) :
    (flatten ref p).length = cost p := by
  induction p generalizing ref with
  | empty => rfl
  | gate g =>
    cases g with
    | adjacent s => rfl
    | panel d x y fit back =>
      cases back <;> simp [flatten,links,direct_length,cost]
  | seq p q hp hq => rw [flatten,List.length_append,hp,hq,cost]
  | call _ _ ih => exact ih _

theorem bank_cost_eq (fit : a+b ≤ N) (cs : Fin b → Bool) (j : ℕ) (hj : j ≤ b/2) :
    cost (bankAt a fit cs j) = j := by
  induction j with
  | zero => rfl
  | succ j ih =>
    rw [bankAt,dif_pos (by omega),cost,ih (by omega)]
    rfl

/-- The defect from b² in eight times the gather cost. -/
def remainder (b : ℕ) := if b%2 = 0 then 2*b else 1

private theorem split_cost {u v s t : ℕ} (even : u%2 = 0)
    (h : 8*s + remainder u = u^2) (k : 8*t + remainder v = v^2) :
    8*(s+(t+u/2*((v+1)/2))) + remainder (u+v) = (u+v)^2 := by
  unfold remainder at h k ⊢
  rw [if_pos even] at h
  have eq : u = 2*(u/2) := by omega
  by_cases e : v%2 = 0
  · rw [if_pos e] at k
    rw [if_pos (by omega)]
    have cross : 8*(u/2*((v+1)/2)) = 2*u*v := by
      have f : v = 2*((v+1)/2) := by omega
      conv_rhs => rw [eq,f]
      ring
    linarith only [h,k,cross]
  · rw [if_neg e] at k
    rw [if_neg (by omega)]
    have cross : 8*(u/2*((v+1)/2)) = 2*u*(v+1) := by
      have f : v+1 = 2*((v+1)/2) := by omega
      conv_rhs => rw [eq,f]
      ring
    linarith only [h,k,cross]

theorem gather_cost (fit : a+b ≤ N) :
    8 * cost (gatherAt a b fit) + remainder b = b^2 := by
  induction b using Nat.strong_induction_on generalizing a with
  | h b ih =>
    rw [gatherAt,cost]
    split
    · rename_i small
      rw [leafAt]
      split
      · subst b; rfl
      · rw [cost]
        interval_cases b <;> first | rfl | omega
    · rw [cost,cost]
      have h := split_cost (split_even b)
        (ih (Benes.split b) (by unfold Benes.split; omega) (a := a) (by unfold Benes.split; omega))
        (ih (backWidth b) (by unfold backWidth Benes.split; omega)
          (a := a+Benes.split b) (by unfold backWidth Benes.split; omega))
      rw [show Benes.split b + backWidth b = b by unfold backWidth Benes.split; omega] at h
      exact h

private theorem halves {b t : ℕ} (hb : 2 ≤ b) (ht : 8*t+remainder b = b^2) :
    b/2 + t + ((b+1)/2)^2 + (b/2)^2 + t + b/2 ≤ b^2 := by
  unfold remainder at ht
  split at ht
  · have even : b/2+b/2 = b := by omega
    have sum : (b+1)/2 = b/2 := by omega
    rw [sum]
    nlinarith [congrArg (fun x : ℕ => x^2) even]
  · have odd : b/2+b/2+1 = b := by omega
    have sum : (b+1)/2 = b/2+1 := by omega
    rw [sum]
    have pos : 1 ≤ b/2 := by omega
    nlinarith [congrArg (fun x : ℕ => x^2) odd]

theorem action_cost (fit : a+b ≤ N) (g : GroupN b) :
    cost (actionAt a fit g) ≤ b^2 := by
  induction b using Nat.strong_induction_on generalizing a with
  | h b ih =>
    rw [actionAt]
    split
    · exact Nat.zero_le _
    rw [cost]
    split
    · exact Nat.zero_le _
    · rename_i large
      simp only [assembly,cost,cost_adj,bank_cost_eq _ _ _ le_rfl]
      have hi := ih ((b+1)/2) (by omega) (a := a) (by omega) (upperChild g)
      have lo := ih (b/2) (by omega) (a := a+(b+1)/2) (by omega) (lowerChild g)
      have e := halves (Nat.le_of_not_lt large) (gather_cost fit)
      omega

end Fourier.Staircase.Bisection
