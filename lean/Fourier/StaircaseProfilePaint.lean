import Fourier.StaircaseProfileWire

/-!
# Setting a fixed binary pattern

Only the one-bits of the target require X gates. Blank scratch and
the inactive part of the coordinate register incur no gate charge.
-/

noncomputable section
namespace Fourier.Staircase.Profile.Wire
open CliffordT CliffordT.Reversible

variable {n q : ℕ}

def ones (w : Bits q) := ∑ i, if w i then 1 else 0

theorem ones_le (w : Bits q) : ones w ≤ q := by
  apply le_trans (b := ∑ _i : Fin q, (1:ℕ))
  · exact Finset.sum_le_sum fun _ _ => by split <;> decide
  · simp

@[simp] theorem ones_blank (q : ℕ) : ones (blank q) = 0 := by simp [ones,blank]

@[simp] theorem ones_append (x : Bits n) (y : Bits q) :
    ones (Fin.append x y) = ones x + ones y := by
  simp only [ones,Fin.sum_univ_add,Fin.append_left,Fin.append_right]

def paint (w : Bits q) := (List.finRange q).flatMap (fun i =>
  if w i then [Reversible.x i] else [])

theorem paint_price (w : Bits q) : bill (paint w) = ones w := by
  let f := fun i => if w i then [Reversible.x i] else []
  have h (is : List (Fin q)) : bill (is.flatMap f) =
      (is.map (fun i => if w i then 1 else 0)).sum := by
    induction is with
    | nil => rfl
    | cons i is ih =>
      rw [List.flatMap_cons,bill_append,List.map_cons,List.sum_cons,ih]
      dsimp only [f]
      split <;> rfl
  rw [paint,h,ones,← List.sum_ofFn,List.ofFn_eq_map]

theorem paint_at (u w : Bits q) (i : Fin q) : execute (paint u) w i = (w i ^^ u i) := by
  let f := fun j => if u j then [Reversible.x j] else []
  have h (is : List (Fin q)) (nd : is.Nodup) (x : Bits q) : execute (is.flatMap f) x i =
      (x i ^^ (if i ∈ is then u i else false)) := by
    induction is generalizing x with
    | nil => simp
    | cons j is ih =>
      obtain ⟨miss,nd⟩ := List.nodup_cons.mp nd
      rw [List.flatMap_cons,execute_append,ih nd]
      by_cases e : i = j
      · subst j
        cases hu : u i <;> simp [f,hu,miss,Reversible.update,CliffordT.flip]
      · cases hu : u j <;> simp [f,hu,e,Reversible.update,CliffordT.flip]
  simpa only [List.mem_finRange,if_true] using h _ (List.nodup_finRange _) w

end Fourier.Staircase.Profile.Wire
