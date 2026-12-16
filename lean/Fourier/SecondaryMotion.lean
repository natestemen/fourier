import Fourier.SecondaryPositions
import Fourier.BenesPanel

/-!
# The actual permutations of the secondary crossings

Each adjacent band crossing is one stable exchange on the physical
interval given by its prefix and its two lengths. Summing current
prefix lengths does not require copying any tableau. The checked
trace proves that every requested interval fits, including at
zero width, and transports every within-band coordinate.
-/

noncomputable section
namespace Fourier.Secondary
open Benes Young Young.Cut Young.Cut.Panel

def Move.run (N : ℕ) (w : Slot → ℕ) (a : ℕ) (m : Move) : Program N :=
  if h : a+width w m.pre + (w m.x + w m.y) ≤ N then
    .gate (.panel (a+width w m.pre) (w m.x) (w m.y) h false)
  else .empty

def run (N : ℕ) (w : Slot → ℕ) (a : ℕ) : List Move → Program N
  | [] => .empty
  | m :: ms => .seq (m.run N w a) (run N w a ms)

variable {N a k : ℕ} {w : Slot → ℕ} {p r xs ys : List Slot}
  {x y z : Slot} {ms : List Move}

theorem step_fit (fit : a + width w (p ++ x :: y :: r) ≤ N) :
    a + width w p + (w x + w y) ≤ N := by
  simp only [width_append,width_cons] at fit
  omega

theorem step_transport (fit : a + width w (p ++ x :: y :: r) ≤ N)
    (i : Fin N) (inside : k < w z) (h : Loc w z k a (p ++ x :: y :: r) i.val) :
    Loc w z k a (p ++ y :: x :: r)
      (((Move.mk p x y).run N w a).perm i).val := by
  rw [Move.run,dif_pos (step_fit fit),Program.perm,Gate.perm,if_neg (by decide),panel_at]
  dsimp only
  rw [loc_append,Loc,Loc] at h ⊢
  rcases h with h|⟨rfl,h⟩|⟨rfl,h⟩|h
  · have b := h.bounds inside
    rw [if_pos b.2]
    exact Or.inl h
  · right;right;left
    exact ⟨rfl,by split_ifs <;> omega⟩
  · right;left
    exact ⟨rfl,by split_ifs <;> omega⟩
  · have b := h.bounds inside
    right;right;right
    rw [show a+width w p+w y+w x = a+width w p+w x+w y by omega]
    split_ifs <;> first | exact h | omega

theorem step_outside (fit : a + width w (p ++ x :: y :: r) ≤ N)
    (i : Fin N) (h : i.val < a ∨ a + width w (p ++ x :: y :: r) ≤ i.val) :
    ((Move.mk p x y).run N w a).perm i = i := by
  rw [Move.run,dif_pos (step_fit fit),Program.perm,Gate.perm,if_neg (by decide)]
  apply put_outside
  dsimp only
  simp only [width_append,width_cons] at h
  omega

theorem flip_width :
    width w (p ++ y :: x :: r) = width w (p ++ x :: y :: r) := by
  simp only [width_append,width_cons]
  omega

theorem Trace.transport (t : Trace xs ms ys) (fit : a + width w xs ≤ N)
    (i : Fin N) (inside : k < w z) (h : Loc w z k a xs i.val) :
    Loc w z k a ys ((run N w a ms).perm i).val := by
  induction t generalizing i with
  | nil => exact h
  | @cons p x y r ms endList tail ih =>
    rw [run,Program.perm,Equiv.Perm.mul_apply]
    exact ih (by rwa [flip_width]) _ (step_transport fit i inside h)

theorem Trace.outside (t : Trace xs ms ys) (fit : a + width w xs ≤ N)
    (i : Fin N) (h : i.val < a ∨ a + width w xs ≤ i.val) :
    (run N w a ms).perm i = i := by
  induction t with
  | nil => rfl
  | @cons p x y r ms endList tail ih =>
    rw [run,Program.perm,Equiv.Perm.mul_apply,step_outside fit i h]
    exact ih (by rwa [flip_width]) (by rwa [flip_width])

theorem Trace.valid (t : Trace xs ms ys) (fit : a + width w xs ≤ N) :
    let q := run N w a ms
    q.Within a (width w xs) ∧ q.Valid ∧ q.Scheduled ∧ q.calls = [] ∧
    q.primitives = ms.length := by
  induction t with
  | nil => exact ⟨by trivial,by trivial,by trivial,rfl,rfl⟩
  | @cons p x y r ms endList tail ih =>
    specialize ih (by rwa [flip_width])
    rw [flip_width] at ih
    dsimp only at ih ⊢
    obtain ⟨u,v,z,c,h⟩ := ih
    rw [run,Move.run,dif_pos (step_fit fit)]
    refine ⟨⟨⟨Nat.le_add_right _ _,?_⟩,u⟩,⟨by trivial,v⟩,⟨by trivial,z⟩,?_,?_⟩
    · simp only [width_append,width_cons];omega
    · rw [Program.calls,c];rfl
    · rw [Program.primitives,h,Program.primitives,List.length_cons,Nat.add_comm]

end Fourier.Secondary
