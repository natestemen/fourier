import Fourier.StaircaseExchangeBankProject

/-!
# Tracking vertices through padded cells

The projection changes only at the addressed vertex. At active rows
the projection is one-to-one on that vertex. At an idle row, the
old midpoint is the left neighbor and the new one is the right.
-/

namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Edge

variable {c i j : ℕ} (B : Banks c) (a p s : Frontier)

def address (i : ℕ) := (project B (a.take i)).length

theorem reaches (j : ℕ) (h : j < (project B a).length) :
    ∃ i < a.length, address B a i = j := by
  induction a generalizing j with
  | nil => simp [project] at h
  | cons e a ih =>
    cases f : edge B e with
    | none =>
      have g : j < (project B a).length := by simpa [project,f] using h
      obtain ⟨i,hi,rfl⟩ := ih j g
      exact ⟨i+1,Nat.succ_lt_succ hi,by simp [address,project,f]⟩
    | some v =>
      cases j with
      | zero => exact ⟨0,Nat.succ_pos _,rfl⟩
      | succ j =>
        have g : j < (project B a).length := by simpa [project,f] using h
        obtain ⟨i,hi,rfl⟩ := ih j g
        exact ⟨i+1,Nat.succ_lt_succ hi,by simp [address,project,f]⟩

theorem short (i : ℕ) : address B a i ≤ (project B a).length := by
  have e : project B (a.take i) ++ project B (a.drop i) = project B a := by
    unfold project;rw [← List.filterMap_append,List.take_append_drop]
  rw [address,← e,List.length_append]
  exact Nat.le_add_right _ _

theorem outside (k : ℕ) (off : k ≠ p.length+1) :
    address B (p ++ row i :: col j :: s) k = address B (p ++ col j :: row i :: s) k ∧
      (rank B i = none ∨ address B (p ++ row i :: col j :: s) k ≠ (project B p).length+1) := by
  by_cases lo : k ≤ p.length
  · have e (t : Frontier) : address B (p ++ t) k = address B p k := by
      rw [address,List.take_append_of_le_length lo];rfl
    rw [e,e]
    exact ⟨rfl,.inr (Nat.ne_of_lt (Nat.lt_succ_of_le (short B p k)))⟩
  obtain ⟨d,rfl⟩ := Nat.exists_eq_add_of_le (show p.length+2 ≤ k by omega)
  rw [Nat.add_assoc,Nat.add_comm 2]
  cases f : rank B i <;>
    simp [address,List.take_length_add_append,project,edge,f]

theorem middle_in :
    address B (p ++ row i :: col j :: s) (p.length+1) =
      (project B p).length + if rank B i = none then 0 else 1 := by
  cases f : rank B i <;> simp [address,List.take_length_add_append,project,edge,f]

theorem middle_out :
    address B (p ++ col j :: row i :: s) (p.length+1) = (project B p).length+1 := by
  simp [address,List.take_length_add_append,project,edge]

theorem left :
    address B (p ++ row i :: col j :: s) p.length = (project B p).length := by
  simp [address]

theorem right :
    address B (p ++ row i :: col j :: s) (p.length+2) =
      (project B p).length + if rank B i = none then 1 else 2 := by
  cases f : rank B i <;> simp [address,List.take_length_add_append,project,edge,f]

end Fourier.Staircase.Exchange.OpenRun.Padding
