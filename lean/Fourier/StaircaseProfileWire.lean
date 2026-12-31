import Fourier.StaircaseProfilePad

/-!
# Moving a field between arbitrary sets of wires

A list of at most three CNOTs per field bit suffices. The two sets of
positions may overlap. Unselected bits are permuted among themselves.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Wire
open CliffordT CliffordT.Reversible Equiv

variable {n q : ℕ}

def swapWord (a b : Fin q) : List (Reversible q) :=
  if h : a = b then [] else [.cx a b h, .cx b a (Ne.symm h), .cx a b h]

theorem swap_price (a b : Fin q) : bill (swapWord a b) ≤ 3 := by
  rw [swapWord]
  split
  · exact Nat.zero_le _
  · exact le_rfl

theorem swap_at (a b : Fin q) (w : Bits q) :
    execute (swapWord a b) w = w ∘ Equiv.swap a b := by
  rw [swapWord]
  split
  · next h => simp [h]
  · next h =>
    funext i
    simp only [execute_cons, execute_nil,Function.comp_apply]
    by_cases l : i = a
    · subst i
      rw [cx_other _ h,cx_target,cx_other _ h,cx_target,Equiv.swap_apply_left]
      cases w a <;> cases w b <;> rfl
    by_cases r : i = b
    · subst i
      rw [cx_target,cx_other _ (Ne.symm h),cx_target,cx_target,cx_other _ h,cx_target,
        Equiv.swap_apply_right]
      cases w a <;> cases w b <;> rfl
    rw [cx_other _ r,cx_other _ l,cx_other _ r,Equiv.swap_apply_of_ne_of_ne l r]

variable (src dst : Fin n ↪ Fin q)

theorem pin (js : List (Fin n)) :
    ∃ (gs : List (Reversible q)) (π : Perm (Fin q)), bill gs ≤ 3*js.length ∧
      (∀ w, execute gs w = w ∘ π) ∧ (∀ i ∈ js, π (dst i) = src i) := by
  induction js with
  | nil => exact ⟨[],1,le_rfl,fun _ => rfl,by simp⟩
  | cons j js ih =>
    obtain ⟨gs,π,cost,atWord,onList⟩ := ih
    let a := dst j
    let b := π.symm (src j)
    refine ⟨gs ++ swapWord a b,(Equiv.swap a b).trans π,?_,?_,?_⟩
    · rw [bill_append,List.length_cons,Nat.mul_succ]
      exact Nat.add_le_add cost (swap_price a b)
    · intro w
      rw [execute_append,atWord,swap_at]
      rfl
    · intro i hi
      by_cases same : i = j
      · subst i
        simp only [a,b,trans_apply,Equiv.swap_apply_left,apply_symm_apply]
      have off : dst i ≠ a := fun e => same (dst.injective e)
      have ok := onList i ((List.mem_cons.mp hi).resolve_left same)
      have sep : dst i ≠ b := by
        intro e
        apply same
        apply src.injective
        rw [← ok,e]
        exact π.apply_symm_apply _
      rw [trans_apply,Equiv.swap_apply_of_ne_of_ne off sep,ok]

theorem move :
    ∃ (gs : List (Reversible q)) (π : Perm (Fin q)), bill gs ≤ 3*n ∧
      (∀ w, execute gs w = w ∘ π) ∧ (∀ i, π (dst i) = src i) := by
  obtain ⟨gs,π,cost,h,a⟩ := pin src dst (List.finRange n)
  exact ⟨gs,π,by simpa using cost,h,fun i => a i (List.mem_finRange _)⟩

end Fourier.Staircase.Profile.Wire
