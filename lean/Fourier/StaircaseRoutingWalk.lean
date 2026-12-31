import Fourier.StaircaseRouting

/-!
# The moving vertex for a region in column order

A column is the half-open range [a,c) of rows to cross. From height p
the vertex passes p-a rows before entering that column. It finishes at
height c. Empty columns still use one event. The last walk goes to zero.
-/

namespace Fourier.Staircase.Routing.Walk

inductive Action where
  | passRow (i : ℕ)
  | passColumn (j : ℕ)
  | cross (i j : ℕ)
  | back (j : ℕ)

def rows (p a : ℕ) := (List.range (p-a)).map (fun i => Action.passRow (p-1-i))

def column (j a d : ℕ) : List Action :=
  if d = 0 then [.passColumn j]
  else (List.range d).flatMap fun i =>
    (if i = 0 then [] else [Action.back j]) ++ [.cross (a+i) j]

def actions (p j : ℕ) : List (ℕ × ℕ) → List Action
  | [] => rows p 0
  | (a,c)::xs => rows p a ++ column j a (c-a) ++ actions c (j+1) xs

def fits (p : ℕ) : List (ℕ × ℕ) → Prop
  | [] => True
  | (a,c)::xs => a ≤ p ∧ a ≤ c ∧ fits c xs

def cells (j : ℕ) : List (ℕ × ℕ) → List (ℕ × ℕ)
  | [] => []
  | (a,c)::xs => (List.range (c-a)).map (fun i => (a+i,j)) ++ cells (j+1) xs

def crossing : Action → Option (ℕ × ℕ)
  | .cross i j => some (i,j)
  | _ => none

theorem column_crossing (j a d : ℕ) :
    (column j a d).filterMap crossing = (List.range d).map fun i => (a+i,j) := by
  unfold column
  split
  · subst d; rfl
  generalize List.range d = l
  induction l with
  | nil => rfl
  | cons i l ih =>
    rw [List.flatMap_cons,List.filterMap_append,ih]
    by_cases h : i = 0 <;> simp [h,crossing]

theorem column_length (j a d : ℕ) : (column j a d).length ≤ 2*d+1 := by
  unfold column
  split
  · simp
  suffices ∀ l : List ℕ, (l.flatMap fun i =>
      (if i = 0 then [] else [Action.back j]) ++ [Action.cross (a+i) j]).length ≤ 2*l.length by
    simpa using (this (List.range d)).trans (Nat.le_succ _)
  intro l
  induction l with
  | nil => simp
  | cons i l ih =>
    rw [List.flatMap_cons,List.length_append,List.length_cons]
    split <;> simp only [List.length_append,List.length_cons,List.length_nil] <;> omega

theorem rows_crossing (p a : ℕ) : (rows p a).filterMap crossing = [] := by
  simp [rows,List.filterMap_map,crossing]

variable {p : ℕ} {xs : List (ℕ × ℕ)}

theorem order (p j : ℕ) (xs : List (ℕ × ℕ)) :
    (actions p j xs).filterMap crossing = cells j xs := by
  induction xs generalizing p j with
  | nil => exact rows_crossing _ _
  | cons x xs ih =>
    obtain ⟨a,c⟩ := x
    rw [actions,cells,List.filterMap_append,List.filterMap_append,rows_crossing,
      List.nil_append,column_crossing,ih]

theorem bound (j : ℕ) (h : fits p xs) :
    (actions p j xs).length ≤ 3*(cells j xs).length + p + xs.length := by
  induction xs generalizing p j with
  | nil => simp [actions,rows,cells]
  | cons x xs ih =>
    obtain ⟨a,c⟩ := x
    obtain ⟨ha,hc,hx⟩ := h
    have := ih (j+1) hx
    have := column_length j a (c-a)
    simp only [cells,actions,rows,List.length_append,List.length_map,List.length_range,
      List.length_cons]
    omega

end Fourier.Staircase.Routing.Walk
