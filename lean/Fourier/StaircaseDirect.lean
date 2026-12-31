import Fourier.StaircaseAssembly

/-!
# Direct exchange below the ambient-dependent cutoff

All switches use a single retained enable wire. For an exchange of two
intervals of lengths x and y, a word of exactly xy switches suffices.
The same gate list works for both settings of the control in superposition.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Synthesis Young Young.Cut

variable {r N a x y : ℕ} (c : Fin r)

/-- Move the next label of the second interval to the front of the first. -/
def slide (a : ℕ) : (x : ℕ) → a+(x+1) ≤ N → List (Link r N)
  | 0, _ => []
  | u+1, h =>
    ⟨c,⟨a+u,by omega⟩,⟨a+u+1,by omega⟩,rfl⟩ :: slide a u (by omega)

def direct (a x : ℕ) : (y : ℕ) → a+(x+y) ≤ N → List (Link r N)
  | 0, _ => []
  | v+1, h => direct a x v (by omega) ++ slide c (a+v) x (by omega)

theorem slide_length (h : a+(x+1) ≤ N) : (slide c a x h).length = x := by
  induction x with
  | zero => rfl
  | succ x ih => rw [slide,List.length_cons,ih]

theorem direct_length (h : a+(x+y) ≤ N) : (direct c a x y h).length = x*y := by
  induction y with
  | zero => simp [direct]
  | succ y ih => rw [direct,List.length_append,ih,slide_length,Nat.mul_succ]

variable (u : Bits r)

theorem slide_eq (h : a+(x+1) ≤ N) :
    product (slide c a x h) u = if u c then Benes.put a h (exchange x 1) else 1 := by
  induction x with
  | zero =>
    rw [slide,product]
    split
    · apply Equiv.ext
      intro i
      apply Fin.ext
      rw [Equiv.Perm.one_apply,Benes.panel_at]
      split_ifs <;> omega
    · rfl
  | succ x ih =>
    rw [slide,product,ih,Link.perm]
    cases e : u c
    · simp
    · simp only [if_true]
      apply Equiv.ext
      intro i
      apply Fin.ext
      rw [Equiv.Perm.mul_apply,Benes.panel_at,Benes.panel_at,Equiv.swap_apply_def]
      simp only [Fin.ext_iff,apply_ite Fin.val]
      split_ifs <;> omega

theorem direct_eq (h : a+(x+y) ≤ N) :
    product (direct c a x y h) u = if u c then Benes.put a h (exchange x y) else 1 := by
  induction y with
  | zero =>
    rw [direct,product]
    split
    · apply Equiv.ext
      intro i
      apply Fin.ext
      rw [Equiv.Perm.one_apply,Benes.panel_at]
      split_ifs <;> omega
    · rfl
  | succ y ih =>
    rw [direct,product_append,ih,slide_eq]
    cases e : u c
    · simp
    · simp only [if_true]
      apply Equiv.ext
      intro i
      apply Fin.ext
      rw [Equiv.Perm.mul_apply,Benes.panel_at,Benes.panel_at,Benes.panel_at]
      split_ifs <;> omega

end Fourier.Staircase.Switch.Bank
