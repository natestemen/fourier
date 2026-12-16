import Fourier.BatchLevel
import Fourier.FmmGate

/-!
# A rotation reading two unsigned words from a loaded bank

A single XOR supplies the padding zero for each invocation, so no
extra zero wire is required in the lookup output. Both count fields
are little-endian. The last field enables the rotation.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch.Ratio
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Cordic Rotation Synthesis
  FiniteExterior

variable {m b j : ℕ}
abbrev Payload (b : ℕ) := Bits (b+b+1)

def digit (side : Bool) (i : Fin b) : Fin (b+b+1) :=
  (if side then i.natAdd b else i.castAdd b).castSucc

def angle (x : Payload b) := desired (x (Fin.last _))
  (Compare.value (x ∘ digit false)) (Compare.value (x ∘ digit true))

variable (p : Fin (b+b+1) ↪ Fin m) (h : b ≤ 2*j)

def program : Program m 1 :=
  Program.nil.snoc (.xor (p (Fin.last _)) (p (Fin.last _)))

def enable := (p (Fin.last _)).castSucc

def raw (s : Bool) : Word b (m+1) := fun i => (p (digit s i)).castSucc

def control (s : Bool) := Fmm.Operands.pad (Fin.last m) (raw p s) h

theorem read_control (s : Bool) (x : Bits m) :
    read (program p) (control p h s) x = Compare.value (x ∘ p ∘ digit s) := by
  have z : (program p).values x (Fin.last m) = false := by
    change (program p).values x (Fin.last (m+0)) = false
    rw [program,Program.values_new]
    simp [Op.read]
  rw [control,Fmm.Operands.pad_read _ _ _ _ _ z]
  unfold Arithmetic.read
  congr 1
  funext i
  exact Program.values_old (.nil : Program m 0) (.xor (p (Fin.last _)) (p (Fin.last _))) x (p (digit s i))

theorem physical_eq (x : Bits m) :
    physical (program p) (enable p) (control p h false) (control p h true) x =
      angle (x ∘ p) := by
  rw [physical,read_control,read_control,angle]
  congr 1
  exact Program.values_old _ _ _ _

variable (a : Plan) (K : Routine)

def work (a : Plan) (j : ℕ) := tapeSize 1 j a.b
def price (a : Plan) (K : Routine) (j : ℕ) :=
  30*(1+2100*(j+a.b+1)^2) + (a.b+1)*(2*K.price a.s+2)

def word := Probability.compile K (program p) (enable p)
  (control p h false) (control p h true) a.b a.s

def target := Fmm.Gate.reference a (program p) (enable p)
  (control p h false) (control p h true) (fun x => angle (x ∘ p))

theorem compiled :
    Digit.Block m (work a j) (word p h a K) (target p h a)
      (Fmm.Gate.allowance a) (price a K j) := by
  apply Fmm.Gate.compiled
  intro x
  simp [physical_eq,Fmm.Gate.Close,sq_nonneg]

theorem pair_rule (x : Bits m) (ψ : State (m+work a j+1)) :
    pair (fresh (work a j) x) (target p h a ψ) =
      rot (angle (x ∘ p)) (pair (fresh (work a j) x) ψ) :=
  Fmm.Gate.reference_pair a _ _ _ _ (fun y => angle (y ∘ p)) x ψ

end Fourier.Exterior.Batch.Ratio
