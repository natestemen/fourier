import Fourier.BooleanProgram

/-!
# Clean Boolean oracles with a shared tape

The register holds n data bits, c reusable tape bits and r answer bits.
Any k-instruction program with k ≤ c can use the same layout. After its
results are XORed into arbitrary answer bits, the evaluator is run in
reverse. The tape is exactly zero again, including on coherent inputs.
-/

namespace Fourier.CliffordT.Boolean
open Reversible

variable {n m k r c N B : ℕ}

/-- Copy selected source values, including repetitions, to distinct
targets B through B+r−1 by XOR. -/
def copy (lo : m ≤ B) : {r : ℕ} → B+r ≤ N → (Fin r → Fin m) → List (Reversible N)
  | 0, _, _ => []
  | r+1, hi, o =>
    let j := o (Fin.last r)
    copy lo (r := r) (by omega) (fun i => o i.castSucc) ++
      [.cx (j.castLE (by omega)) ⟨B+r,hi⟩ (by simp only [ne_eq,Fin.ext_iff,Fin.val_castLE]; omega)]

theorem copy_counts (lo : m ≤ B) (hi : B+r ≤ N) (o : Fin r → Fin m) :
    (copy lo hi o).length = r ∧ bill (copy lo hi o) = r := by
  induction r with
  | zero => exact ⟨rfl,rfl⟩
  | succ r ih =>
    obtain ⟨size,priceEq⟩ := ih (by omega) (fun i => o i.castSucc)
    rw [copy,List.length_append,bill_append,size,priceEq]
    exact ⟨rfl,rfl⟩

theorem copy_correct (lo : m ≤ B) (hi : B+r ≤ N) (o : Fin r → Fin m) (w : Bits N) :
    (∀ j : Fin N, j.val < B ∨ B+r ≤ j.val → execute (copy lo hi o) w j = w j) ∧
    (∀ i : Fin r, execute (copy lo hi o) w ⟨B+i.val,by omega⟩ =
      (w ⟨B+i.val,by omega⟩ ^^ w ((o i).castLE (by omega)))) := by
  induction r with
  | zero => exact ⟨fun _ _ => rfl,fun i => Fin.elim0 i⟩
  | succ r ih =>
    obtain ⟨untouched,written⟩ := ih (by omega) (fun i => o i.castSucc)
    rw [copy,execute_append,execute_cons,execute_nil]
    constructor
    · intro j hj
      rw [cx_other _ (show j ≠ (⟨B+r,hi⟩ : Fin N) by
        simp only [ne_eq,Fin.ext_iff]; omega),untouched j (by omega)]
    · intro i
      cases i using Fin.lastCases with
      | cast i =>
        rw [cx_other _ (show (⟨B+i.castSucc.val,by omega⟩ : Fin N) ≠ ⟨B+r,hi⟩ by
          simp only [ne_eq,Fin.ext_iff,Fin.val_castSucc]; omega)]
        exact written i
      | last =>
        simp only [Fin.val_last,cx_target]
        rw [untouched _ (.inr le_rfl),untouched _ (.inl (by simp; omega))]

/-- Clean tape between the unchanged input x and the answer register y. -/
def layout (c : ℕ) (x : Bits n) (y : Bits r) : Bits (n+c+r) := fun j =>
  if hx : j.val < n then x ⟨j.val,hx⟩
  else if hy : n+c ≤ j.val then y ⟨j.val-(n+c),by omega⟩ else false

theorem layout_input (x : Bits n) (y : Bits r) (i : Fin n) :
    layout c x y (i.castLE (by omega)) = x i := by simp [layout]

theorem layout_zero (x : Bits n) (y : Bits r) (j : Fin (n+c+r))
    (lo : n ≤ j.val) (hi : j.val < n+c) : layout c x y j = false := by
  rw [layout,dif_neg lo.not_gt,dif_neg hi.not_ge]

theorem layout_output (x : Bits n) (y : Bits r) (i : Fin r) :
    layout c x y ⟨n+c+i.val,by omega⟩ = y i := by
  simp [layout,show ¬n+c+i.val < n by omega]

theorem layout_below (x : Bits n) (y z : Bits r) (j : Fin (n+c+r))
    (hi : j.val < n+c) : layout c x y j = layout c x z j := by
  simp [layout,hi.not_ge]

namespace Program

variable (p : Program n k) (fit : k ≤ c) (o : Fin r → Fin (n+k))

def answer (x : Bits n) : Bits r := fun i => p.values x (o i)

def addAnswer (x : Bits n) (y : Bits r) : Bits r := fun i => y i ^^ p.answer o x i

/-- Reversible compute, copy, uncompute. Exactly c bits are reserved for
scratch, even if this particular block needs fewer. -/
def oracle : List (Reversible (n+c+r)) :=
  let gs := p.compute (N := n+c+r) (by omega)
  gs ++ copy (B := n+c) (by omega) le_rfl o ++ gs.reverse

theorem oracle_bill : bill (p.oracle fit o) = 2 * p.cost + r := by
  rw [oracle,bill_append,bill_reverse,bill_append,p.compute_bill,(copy_counts _ _ _).2]
  omega

theorem oracle_size : (p.oracle fit o).length ≤ 4*k+r := by
  rw [oracle,List.length_append,List.length_reverse,List.length_append,(copy_counts _ _ _).1]
  have := p.compute_size (N := n+c+r) (by omega)
  omega

theorem oracle_gates : (lower (p.oracle fit o)).length = 2 * p.cost + r :=
  (lower_length _).trans (p.oracle_bill fit o)

theorem oracle_gates_le : (lower (p.oracle fit o)).length ≤ 30*k+r := by
  rw [p.oracle_gates]
  have := p.cost_le
  omega

include fit in
private theorem opened (x : Bits n) (y : Bits r) :
    let h : n+k ≤ n+c+r := by omega
    let w := execute (p.compute h) (layout c x y)
    (∀ i : Fin (n+k), w (i.castLE h) = p.values x i) ∧
    (∀ j : Fin (n+c+r), n+k ≤ j.val → w j = layout c x y j) :=
  p.compute_correct _ x _ (layout_input x y) (fun j lo hi => layout_zero x y j lo (by omega))

theorem execute_oracle (x : Bits n) (y : Bits r) :
    execute (p.oracle fit o) (layout c x y) = layout c x (p.addAnswer o x y) := by
  let gs := p.compute (N := n+c+r) (by omega)
  let w := execute gs (layout c x y)
  let z := p.addAnswer o x y
  have lo : n+k ≤ n+c := by omega
  obtain ⟨data,rest⟩ := p.opened fit x y
  obtain ⟨data',rest'⟩ := p.opened fit x z
  obtain ⟨untouched,written⟩ := copy_correct lo (N := n+c+r) le_rfl o w
  have copied : execute (copy lo le_rfl o) w = execute gs (layout c x z) := by
    funext j
    by_cases hj : j.val < n+c
    · rw [untouched j (.inl hj)]
      by_cases hk : j.val < n+k
      · let i : Fin (n+k) := ⟨j.val,hk⟩
        exact (data i).trans (data' i).symm
      · exact (rest j (by omega)).trans ((layout_below x y z j hj).trans (rest' j (by omega)).symm)
    · let i : Fin r := ⟨j.val-(n+c),by omega⟩
      have hi : j = ⟨n+c+i.val,by omega⟩ := Fin.ext (Nat.add_sub_of_le (by omega)).symm
      rw [hi,written]
      unfold w gs
      rw [data,rest _ (by simp; omega),rest' _ (by simp; omega),layout_output,layout_output]
      rfl
  change execute (gs ++ copy lo le_rfl o ++ gs.reverse) (layout c x y) = _
  rw [execute_append,execute_append]
  exact (congrArg (execute gs.reverse) copied).trans (execute_reverse gs (layout c x z))

/-- Pointwise equality of complex amplitudes, with the complete clean
input and output labels, for any ambient quantum state. -/
theorem amplitude (x : Bits n) (y : Bits r) (ψ : State (n+c+r)) :
    eval (lower (p.oracle fit o)) ψ (layout c x (p.addAnswer o x y)) =
      ψ (layout c x y) := by
  rw [← p.execute_oracle fit o x y]
  exact eval_lower _ _ _

end Program

/-- Workload with a common input and answer layout. Different jobs can
select different intermediate values and use different tape lengths. -/
structure Job (n r : ℕ) where
  size : ℕ
  program : Program n size
  output : Fin r → Fin (n+size)

namespace Job

def workspace : List (Job n r) → ℕ
  | [] => 0
  | j :: js => max j.size (workspace js)

def compile : (js : List (Job n r)) → workspace js ≤ c → List (Reversible (n+c+r))
  | [], _ => []
  | j :: js, h =>
    j.program.oracle (le_trans (le_max_left _ _) h) j.output ++
      compile js (le_trans (le_max_right _ _) h)

def applyAll (x : Bits n) (y : Bits r) (js : List (Job n r)) : Bits r :=
  js.foldl (fun v j => j.program.addAnswer j.output x v) y

/-- The common tape needs only the maximum number of instructions in
one job. Neither unused space nor previous results are read as scratch. -/
theorem compile_correct (js : List (Job n r)) (fit : workspace js ≤ c)
    (x : Bits n) (y : Bits r) :
    execute (compile js fit) (layout c x y) = layout c x (applyAll x y js) := by
  induction js generalizing y with
  | nil => rfl
  | cons j js ih => rw [compile,execute_append,Program.execute_oracle,ih]; rfl

theorem compile_gates (js : List (Job n r)) (fit : workspace js ≤ c) :
    (lower (compile js fit)).length = (js.map fun j => 2*j.program.cost+r).sum := by
  rw [← bill_eq_length]
  induction js with
  | nil => rfl
  | cons j js ih => rw [compile,bill_append,Program.oracle_bill,ih]; rfl

/-- A closed circuit with the computed minimum common tape capacity
for this allocation rule. -/
def circuit (js : List (Job n r)) : Circuit (n+workspace js+r) :=
  lower (compile js le_rfl)

theorem circuit_gates (js : List (Job n r)) :
    (circuit js).length ≤ 30*(js.map Job.size).sum + r*js.length := by
  rw [circuit,compile_gates]
  induction js with
  | nil => simp
  | cons j js ih =>
    simp only [List.map_cons,List.sum_cons,List.length_cons,Nat.mul_succ,Nat.mul_add]
    have := j.program.cost_le
    omega

theorem circuit_amplitude (js : List (Job n r)) (x : Bits n) (y : Bits r)
    (ψ : State (n+workspace js+r)) :
    eval (circuit js) ψ (layout (workspace js) x (applyAll x y js)) =
      ψ (layout (workspace js) x y) := by
  rw [← compile_correct js le_rfl x y]
  exact eval_lower _ _ _

end Job
end Fourier.CliffordT.Boolean

namespace Fourier.CliffordT.Reversible

/-- Exact permutation columns. In particular a clean input cannot leak
amplitude onto any other assignment of the tape. -/
theorem eval_lower_basis {N : ℕ} (gs : List (Reversible N)) (w : Bits N) :
    eval (lower gs) (EuclideanSpace.basisFun (Bits N) ℂ w) =
      EuclideanSpace.basisFun (Bits N) ℂ (execute gs w) := by
  have inv : Function.LeftInverse (execute gs.reverse) (execute gs) := execute_reverse gs
  ext b
  have hb : execute gs (execute gs.reverse b) = b := by
    simpa only [List.reverse_reverse] using execute_reverse gs.reverse b
  rw [← hb,eval_lower,EuclideanSpace.basisFun_apply,PiLp.single_apply,
    EuclideanSpace.basisFun_apply,PiLp.single_apply]
  simp only [inv.injective.eq_iff]

end Fourier.CliffordT.Reversible

namespace Fourier.CliffordT.Boolean
open Reversible

theorem Program.oracle_basis {n k c r : ℕ} (p : Program n k) (fit : k ≤ c)
    (o : Fin r → Fin (n+k)) (x : Bits n) (y : Bits r) :
    eval (lower (p.oracle fit o)) (EuclideanSpace.basisFun _ ℂ (layout c x y)) =
      EuclideanSpace.basisFun _ ℂ (layout c x (p.addAnswer o x y)) := by
  rw [eval_lower_basis,p.execute_oracle]

theorem Job.circuit_basis {n r : ℕ} (js : List (Job n r)) (x : Bits n) (y : Bits r) :
    eval (circuit js) (EuclideanSpace.basisFun _ ℂ (layout (workspace js) x y)) =
      EuclideanSpace.basisFun _ ℂ (layout (workspace js) x (applyAll x y js)) := by
  rw [circuit,eval_lower_basis,compile_correct]

end Fourier.CliffordT.Boolean
