import Fourier.StaircaseStripBoxJobs

/-!
# One reusable answer and scratch area for all corner tests

A scan XORs into an arbitrary destination register. The default answer
is zero if no corner fires. The number of rows is a public capacity.
-/

open scoped Classical
namespace Fourier.Staircase.Peel.Box.Scan
open CliffordT CliffordT.Boolean CliffordT.Reversible

variable {r n d k : ℕ} (J : Fin r → Job n d) (fits : ∀ i, (J i).size ≤ k)

def xs (u v : Bits d) : Bits d := fun i => u i ^^ v i

theorem zero (u : Bits d) : xs u (fun _ => false) = u := by ext; simp [xs]

theorem cap (l : List (Fin r)) (h : ∀ i, (J i).size ≤ k) : Job.workspace (l.map J) ≤ k := by
  induction l with
  | nil => exact Nat.zero_le _
  | cons i l ih => exact max_le (h i) ih

def circuit : Circuit (n+k+d) :=
  lower (Job.compile ((List.finRange r).map J) (cap _ _ fits))

theorem price (l : List (Fin r)) (h : ∀ i, (J i).size ≤ k) :
    (lower (Job.compile (l.map J) (cap _ _ h))).length ≤ l.length * (30*k+d) := by
  rw [Job.compile_gates]
  induction l with
  | nil => simp
  | cons i l ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons]
    rw [Nat.succ_mul l.length]
    have := (J i).program.cost_le
    have := h i
    omega

theorem gates : (circuit J fits).length ≤ r * (30*k+d) := by
  simpa only [List.length_finRange] using price J (List.finRange r) fits

variable (x : Bits n) (v : Bits d) (E : Fin r → Prop) [DecidablePred E]
  (hit : ∀ i, (J i).program.answer (J i).output x = if E i then v else fun _ => false)

include hit in
theorem sum (l : List (Fin r)) (nd : l.Nodup)
    (unique : ∀ i j, E i → E j → i = j) (y : Bits d) :
    Job.applyAll x y (l.map J) = if ∃ i ∈ l, E i then xs y v else y := by
  classical
  induction l generalizing y with
  | nil => simp [Job.applyAll]
  | cons i l ih =>
    obtain ⟨miss,nodup⟩ := List.nodup_cons.mp nd
    change Job.applyAll x (xs y ((J i).program.answer (J i).output x)) (l.map J) = _
    rw [ih nodup,hit i]
    by_cases h : E i
    · have no : ¬∃ j ∈ l, E j := by
        rintro ⟨j,hj,ej⟩
        exact miss ((unique j i ej h) ▸ hj)
      rw [if_neg no,if_pos h,if_pos ⟨i,by simp,h⟩]
    · rw [if_neg h,zero]
      simp [h]

include hit in
theorem action (unique : ∀ i j, E i → E j → i = j)
    (valid : (∃ i, E i) ∨ v = fun _ => false) (y : Bits d) :
    eval (circuit J fits) (EuclideanSpace.basisFun _ ℂ (layout k x y)) =
      EuclideanSpace.basisFun _ ℂ (layout k x (xs y v)) := by
  rw [circuit,eval_lower_basis,Job.compile_correct,
    sum J x v E hit _ (List.nodup_finRange r) unique]
  split
  · rfl
  · next h =>
      obtain live|blank := valid
      · obtain ⟨i,hi⟩ := live
        exact (h ⟨i,List.mem_finRange i,hi⟩).elim
      · rw [blank,zero]

end Fourier.Staircase.Peel.Box.Scan
