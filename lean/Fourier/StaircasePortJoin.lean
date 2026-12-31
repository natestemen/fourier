import Fourier.BooleanBatch

/-!
# Feeding one reversible record computation into the next

Reindex each reference of a second Boolean program through the outputs
of the first and append its saved results. The second program can use
both the original input and the intermediate record. Only one clean
oracle is required for the combined answer.
-/

namespace Fourier.Staircase.Port.Join
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {m n k r t : ℕ}

def pull (v : Fin m → Fin n) : Op m → Op n
  | .xor a b => .xor (v a) (v b)
  | .and a b => .and (v a) (v b)
  | .neg a => .neg (v a)

theorem pull_read (v : Fin m → Fin n) (op : Op m) (x : Bits n) :
    (pull v op).read x = op.read (x ∘ v) := by cases op <;> rfl

variable (p : Program n k) (v : Fin m → Fin (n+k))

def extend : {j : ℕ} → Program m j → Ports (Fin (m+j)) n (k+j)
  | 0, .nil => ⟨p,v⟩
  | j+1, .snoc q op =>
    let u := extend q
    ⟨u.tape.snoc (pull u.output op),
      Fin.snoc (n := m+j) (α := fun _ => Fin (n+(k+j+1))) (Fin.castSucc ∘ u.output) (Fin.last (n+(k+j)))⟩

theorem evaluate (q : Program m t) (x : Bits n) :
    (extend p v q).bits x = q.values (p.values x ∘ v) := by
  induction q with
  | nil => rfl
  | @snoc j q op ih =>
    funext i
    change Fin (m+j+1) at i
    rw [extend]
    cases i using Fin.lastCases with
    | last =>
      simp only [Ports.bits,Function.comp_apply,Fin.snoc_last,Program.values_new,pull_read]
      exact congrArg op.read ih
    | cast i =>
      simp only [Ports.bits,Function.comp_apply,Fin.snoc_castSucc,Program.values_old]
      exact congrFun ih i

variable (A : Job n r) (B : Job (r+n) t)

def combined := extend A.program (Fin.append A.output (fun i => i.castAdd A.size)) B.program

def answer (x : Bits n) := A.program.answer A.output x

theorem old (p : Program n k) (x : Bits n) (i : Fin n) :
    p.values x (i.castAdd k) = x i := by
  induction p with
  | nil => rfl
  | snoc p g ih => exact (Program.values_old p g x (i.castAdd _)).trans ih

theorem combined_read (x : Bits n) : (combined A B).bits x =
    B.program.values (Fin.append (answer A x) x) := by
  rw [combined,evaluate]
  congr 1
  funext i
  cases i using Fin.addCases with
  | left i => simp [answer,Program.answer]
  | right i =>
    simp only [Function.comp_apply,Fin.append_right]
    exact old _ _ _

def joint : Job n (r+t) where
  size := A.size+B.size
  program := (combined A B).tape
  output := (combined A B).output ∘ Fin.append
    (fun i : Fin r => (i.castAdd n).castAdd B.size) B.output

theorem joint_answer (x : Bits n) :
    answer (joint A B) x = Fin.append (answer A x) (answer B (Fin.append (answer A x) x)) := by
  let o := Fin.append (fun i : Fin r => (i.castAdd n).castAdd B.size) B.output
  change (combined A B).bits x ∘ o = _
  rw [combined_read]
  funext i
  cases i using Fin.addCases with
  | left i => simp only [o,Function.comp_apply,Fin.append_left,old]
  | right i => simp only [o,Function.comp_apply,Fin.append_right,answer,Program.answer]

def zeros (s : ℕ) (i : Fin n) : Job n (r+s) where
  size := A.size+1
  program := A.program.snoc (.xor (i.castAdd _) (i.castAdd _))
  output := Fin.append (Fin.castSucc ∘ A.output) (fun _ => Fin.last _)

theorem zeros_answer (s : ℕ) (i : Fin n) (x : Bits n) :
    answer (zeros A s i) x = Fin.append (answer A x) (fun _ => false) := by
  funext j
  cases j using Fin.addCases <;>
    simp [zeros,answer,Program.answer,Op.read]

end Fourier.Staircase.Port.Join
