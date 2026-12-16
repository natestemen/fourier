import Fourier.BenesYoung

/-!
# A direct base case for stable exchange

Pass the rightmost remaining letter of the first band over the
second band, then repeat. The adjacent word has exactly x y letters
and touches no position outside the stated interval.
-/

noncomputable section
namespace Fourier.Benes
open Young Young.Cut Equiv
variable {N a x y : ℕ}

def Program.Simple : Program N → Prop
  | .empty | .gate (.adjacent _) => True
  | .seq p q => p.Simple ∧ q.Simple
  | _ => False

theorem Program.Simple.noCalls {p : Program N} (s : p.Simple) : p.calls = [] := by
  induction p with
  | empty | gate => rfl
  | seq p q u v => rw [calls,u s.1,v s.2];rfl
  | call => contradiction

def pushOne (a : ℕ) : (y : ℕ) → a+(1+y) ≤ N → Program N
  | 0,_ => .empty
  | y+1,_ => .seq (pushOne a y (by omega))
      (.gate (.adjacent ⟨⟨a+y,by omega⟩,⟨a+y+1,by omega⟩,rfl,true⟩))

theorem pushOne_at (fit : a+(1+y) ≤ N) (i : Fin N) :
    ((pushOne a y fit).perm i).val =
      if i.val < a then i.val else if i.val = a then a+y
      else if i.val < a+(1+y) then i.val-1 else i.val := by
  induction y with
  | zero =>
    simp only [pushOne,Program.perm,Perm.one_apply]
    split_ifs <;> omega
  | succ y ih =>
    have e := ih (by omega)
    simp only [pushOne,Program.perm,Gate.perm,Switch.perm,if_true,Perm.mul_apply,swap_apply_def,
      Fin.ext_iff,apply_ite Fin.val]
    split_ifs at e ⊢ <;> omega

theorem pushOne_size (fit : a+(1+y) ≤ N) :
    (pushOne a y fit).Simple ∧ (pushOne a y fit).Within a (1+y) ∧
      (pushOne a y fit).localCount = y := by
  induction y with
  | zero => exact ⟨by trivial,by trivial,rfl⟩
  | succ y ih =>
    obtain ⟨h,r,c⟩ := ih (by omega)
    rw [pushOne]
    refine ⟨⟨h,by trivial⟩,⟨r.mono le_rfl (by omega),?_⟩,?_⟩
    · change a ≤ a+y ∧ a+y+1 < a+(1+(y+1))
      omega
    · rw [Program.localCount,c];rfl

def basePanel (a : ℕ) : (x y : ℕ) → a+(x+y) ≤ N → Program N
  | 0,_,_ => .empty
  | x+1,y,_ => .seq (pushOne (a+x) y (by omega)) (basePanel a x y (by omega))

theorem basePanel_perm (fit : a+(x+y) ≤ N) :
    (basePanel a x y fit).perm = put a fit (exchange x y) := by
  induction x with
  | zero =>
    apply Equiv.ext
    intro i
    apply Fin.ext
    rw [basePanel,Program.perm,Perm.one_apply,panel_at]
    split_ifs <;> omega
  | succ x ih =>
    apply Equiv.ext
    intro i
    apply Fin.ext
    rw [basePanel,Program.perm,ih,Perm.mul_apply,panel_at,panel_at,pushOne_at]
    split_ifs <;> omega

theorem basePanel_size (fit : a+(x+y) ≤ N) :
    (basePanel a x y fit).Simple ∧ (basePanel a x y fit).Within a (x+y) ∧
      (basePanel a x y fit).localCount = x*y := by
  induction x with
  | zero => exact ⟨by trivial,by trivial,(Nat.zero_mul y).symm⟩
  | succ x ih =>
    obtain ⟨h,r,c⟩ := ih (by omega)
    obtain ⟨g,t,d⟩ := pushOne_size (show a+x+(1+y) ≤ N from by omega)
    rw [basePanel]
    refine ⟨⟨g,h⟩,⟨t.mono (by omega) (by omega),r.mono le_rfl (by omega)⟩,?_⟩
    rw [Program.localCount,c,d,Nat.succ_mul,Nat.add_comm]

end Fourier.Benes
