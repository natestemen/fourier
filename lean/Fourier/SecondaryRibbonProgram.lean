import Fourier.SecondaryRibbons

/-!
# The full program of mixed ribbon exchanges

The public stage list and run indices are independent of the
saved shapes. The permutation of the flattened ribbon program
equals the band program on every covered interval, including
both empty sides. The count charges no carrier changes within a
stage. Each primitive here is an ideal mixed run exchange.
-/

noncomputable section
namespace Fourier.Secondary
open Benes Young Young.Cut Young.Cut.Panel Layout

variable {N v j s a : ℕ} {P : Plan N} (A : Shapes P v j)

def execute (a : ℕ) : List Crossing → Program N
  | [] => .empty
  | c :: cs => .seq (c.execute A a) (execute a cs)

theorem execute_cert {cs : List Crossing} {xs ys : List Slot}
    (t : Trace xs (cs.map Crossing.move) ys) (mixed : ∀ c ∈ cs, c.Mixed)
    (fit : a + width (volume A) xs ≤ N) :
    (execute A a cs).perm = (run N (volume A) a (cs.map Crossing.move)).perm ∧
    (execute A a cs).primitives ≤ cs.length*v := by
  induction cs generalizing xs with
  | nil => exact ⟨rfl,by simp [execute,Program.primitives]⟩
  | cons c cs ih =>
    obtain ⟨f,⟨p,x,y⟩⟩ := c
    rw [List.map_cons] at t
    cases t with
    | cons tail =>
      let c : Crossing := ⟨f,⟨p,x,y⟩⟩
      have ok := step_fit fit
      obtain ⟨e,g⟩ := ih tail (fun d hd => mixed d (List.mem_cons_of_mem _ hd))
        (by rwa [flip_width])
      rw [execute,List.map_cons,run,Program.perm,Program.perm,c.execute_perm A ok,e,
        Program.primitives,c.execute_slots A ok,c.ribbon_count,List.length_cons,Nat.succ_mul]
      exact ⟨rfl,(Nat.add_le_add (c.cap (mixed c List.mem_cons_self) v) g).trans_eq
        (Nat.add_comm _ _)⟩

def mixedProgram (s : ℕ) := execute A P.a (crossings (schedule s j))

theorem mixed_program (cov : Covers P s j (volume A)) :
    (mixedProgram A s).perm = P.perm ∧ (mixedProgram A s).primitives ≤ 2*j^2*s^2*v := by
  have t := (sweep s j).trace
  rw [← forget] at t
  have fit : P.a + width (volume A) (initial false s j) ≤ N := by
    change P.a + width (volume A) (slots false s j ++ slots true s j) ≤ N
    rw [width_append,cov.first,cov.second]
    exact width_fit P
  obtain ⟨e,h⟩ := execute_cert A t (fun _ hc => all_mixed hc) fit
  rw [forget] at e
  have size := congrArg List.length (forget (schedule s j))
  rw [List.length_map] at size
  rw [size] at h
  exact ⟨e.trans cov.exact,h.trans (Nat.mul_le_mul_right _ (move_bound s j))⟩

theorem mixed_actual {b : ℕ} (sch : Schedule b) (x : P.x ≤ w b) (y : P.y ≤ w b)
    (a : Shapes P (u b) (J (t b))) :
    (mixedProgram a (t b)).perm = P.perm ∧
    (mixedProgram a (t b)).primitives ≤ 2*(J (t b))^2*(t b)^2*u b :=
  mixed_program a (layout sch x y a)

end Fourier.Secondary
