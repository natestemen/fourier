import Fourier.StaircaseActiveSubtract

/-!
# A clean two-bank circuit for the reduced split

Only the lengths in the retained label, the matching and one zero
wire are read. The scratch and the output widths are explicit.
The same circuit erases its answers when these inputs are recovered.
-/

namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
open CliffordT Port.Join Exterior.Batch

structure Counter (n k w : ℕ) where
  zero : Fin n
  start : Bool → Fin w → Fin n
  hits : Bool → Fin k → Fin n

namespace Counter
variable {n k w : ℕ} (R : Counter n k w)

def one (b : Bool) := subtract R.zero (R.start b) k (R.hits b)

def job :=
  joint (R.one false) (connect (R.one true) (fun i : Fin n => Fin.natAdd w i))

def tape (k w : ℕ) := 2*(k*(5*w))

theorem length : R.job.size = tape k w := by
  change (R.one false).size + (connect (R.one true) (fun i : Fin n => Fin.natAdd w i)).size = _
  rw [connect_count,one,one,size,size,tape,two_mul]

def label (w : ℕ) (a b : ℕ) := Fin.append (Digit.binary w a) (Digit.binary w b)

structure Ready (data : Bits n) (a b : ℕ) : Prop where
  zero : data R.zero = false
  left : a + weight (data ∘ R.hits false) = Boolean.Compare.value (data ∘ R.start false)
  right : b + weight (data ∘ R.hits true) = Boolean.Compare.value (data ∘ R.start true)

variable {R} {data : Bits n} {a b : ℕ} (h : R.Ready data a b)
include h

theorem Ready.answer : Port.Join.answer R.job data = label w a b := by
  rw [job,joint_answer,connect_read]
  have e : Fin.append (Port.Join.answer (R.one false) data) data ∘
      (fun i : Fin n => Fin.natAdd w i) = data := funext (Fin.append_right _ _)
  rw [e,one,one,result R.zero _ h.zero _ _ h.left,result R.zero _ h.zero _ _ h.right]
  rfl

omit h in
def oracle (R : Counter n k w) : Circuit (n+tape k w+(w+w)) :=
  Reversible.lower (R.job.program.oracle R.length.le R.job.output)

omit h in
theorem gates (R : Counter n k w) : R.oracle.length ≤ 300*k*w + (w+w) := by
  apply (R.job.program.oracle_gates_le R.length.le R.job.output).trans_eq
  rw [R.length,tape]
  ring

def blank (k w : ℕ) (data : Bits n) := Boolean.layout (tape k w) data (fun _ : Fin (w+w) => false)

def full (k w : ℕ) (data : Bits n) (a b : ℕ) :=
  Boolean.layout (tape k w) data (label w a b)

theorem Ready.write :
    eval R.oracle (ket (blank k w data)) = ket (full k w data a b) := by
  rw [oracle,blank,Boolean.Program.oracle_basis,full]
  have eq : R.job.program.addAnswer R.job.output data (fun _ => false) = label w a b := by
    funext i
    change (false ^^ Port.Join.answer R.job data i) = _
    rw [h.answer]
    simp
  rw [eq]

theorem Ready.clear :
    eval R.oracle (ket (full k w data a b)) = ket (blank k w data) := by
  rw [oracle,full,Boolean.Program.oracle_basis,blank]
  have eq : R.job.program.addAnswer R.job.output data (label w a b) = (fun _ => false) := by
    funext i
    change (label w a b i ^^ Port.Join.answer R.job data i) = _
    rw [h.answer]
    simp
  rw [eq]

end Counter
end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect.Count
