import Fourier.StaircaseProfileRecordLayout

/-!
# A single Boolean program for both strip records

The input record and the depleted record have the same orientation
and lower endpoints. The same computation suffices for both. The
second call copies the lower answer to both banks, allowing exact
cleanup without reading any of the emitted letters.
-/

noncomputable section
namespace Fourier.Staircase.Profile
open CliffordT CliffordT.Boolean CliffordT.Reversible RecordLayout

structure Writer (q r c : ℕ) where
  count : ℕ
  ok : count ≤ c
  prog : Program q count
  mode : Fin 2 → Fin (q+count)
  lower : Fin r → Fin (q+count)
  upper : Fin r → Fin (q+count)

namespace Writer

variable {q r c h v d : ℕ} (B : Writer q r c) (done : Bool)

def output := Fin.append (Fin.append B.mode B.lower) (if done then B.lower else B.upper)

def write (h v d : ℕ) :=
  place (wiring h q r v d c) (Reversible.lower (B.prog.oracle B.ok (B.output done)))

theorem cost (h v d : ℕ) :
    (B.write done h v d).length ≤ 30*B.count + (2+r+r) := by
  rw [write,place_length]
  exact Program.oracle_gates_le _ _ _

variable (w : Bits h) (tag : Bits q) (s : Bits 2) (l u : Bits r)

def Correct :=
  B.prog.answer B.mode tag = s ∧ B.prog.answer B.lower tag = l ∧ B.prog.answer B.upper tag = u

theorem answered (ok : B.Correct tag s l u) :
    B.prog.addAnswer (B.output done) tag (Fin.append (Fin.append (blank 2) (blank r)) (blank r)) =
      Fin.append (Fin.append s l) (if done then l else u) := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    cases i using Fin.addCases with
    | left i =>
      simp only [Program.addAnswer,Program.answer,output,Fin.append_left,blank,Bool.false_xor]
      exact congrFun ok.1 _
    | right i =>
      simp only [Program.addAnswer,Program.answer,output,Fin.append_left,Fin.append_right,
        blank,Bool.false_xor]
      exact congrFun ok.2.1 _
  | right i =>
    simp only [Program.addAnswer,Program.answer,output,Fin.append_right,blank,Bool.false_xor]
    split
    · exact congrFun ok.2.1 _
    · exact congrFun ok.2.2 _

theorem run (ok : B.Correct tag s l u) :
    eval (B.write done h v d) (ket (ribbon w tag (blank 2) (blank r) (blank r) v d c)) =
      ket (ribbon w tag s l (if done then l else u) v d c) := by
  apply place_basis _ _ _ _ (RecordLayout.outside _ _ _ _ _ _ _ _)
  rw [RecordLayout.read,RecordLayout.read,Program.oracle_basis,B.answered done tag s l u ok]

theorem emit (ok : B.Correct tag s l u) :
    let args := fun (a : Bits 2) (x y : Bits r) => Fin.append (Fin.append
      (Fin.append (Fin.append (Fin.append (Fin.append w tag) a) x) y) (blank v)) (blank d)
    eval (B.write done h v d)
      (Digit.ket c (args (blank 2) (blank r) (blank r)) false) =
      Digit.ket c (args s l (if done then l else u)) false := by
  simp only [Digit.ket,← EuclideanSpace.basisFun_apply]
  exact B.run done w tag s l u ok

end Writer
end Fourier.Staircase.Profile
