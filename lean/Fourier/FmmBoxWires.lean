import Fourier.FmmRounding
import Fourier.FmmMomentOracle
import Fourier.BooleanSignExtend

/-!
# Supplying the logarithm evaluator directly from the moment bank

The low coordinate slice, the odd word's leading bit, and all signed
moments are references to existing wires. No comparison with the center
and no arithmetic to sign-extend a moment is included as a black box.
-/

namespace Fourier.Fmm.Integer.Expression
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.RingTape Shared

variable {a : Plan} {n k : ℕ} {X Y : Type*} [Fintype X] [Fintype Y]
  [DecidableEq X] [DecidableEq Y] (S : Strict a X Y) (b : Band a.d)

@[irreducible] def magnitude (a : Plan) := 16*a.W+1

theorem mag_eq (a : Plan) : magnitude a = 16*a.W+1 := by unfold magnitude; rfl

theorem width_ok (a : Plan) : a.d ≤ magnitude a ∧ a.W+1 ≤ magnitude a ∧
    15*a.W < magnitude a := by
  have t := base_le a
  unfold base at t
  rw [mag_eq]
  omega

structure Wires (a : Plan) (n k : ℕ) where
  tape : Program n k
  z : Fin (n+k)
  one : Fin (n+k)
  coordinate : Word a.d (n+k)
  entries : Fin (a.p+1) → Word (span a) (n+k)

namespace Wires
variable (U : Wires a n k)

def fields : Field → Word (magnitude a+1) (n+k)
  | .low => Operands.pad U.z (lowPart (chopped U.coordinate b.1.isLt.le))
      (by have := (width_ok a).1; omega)
  | .pivot => Operands.pad U.z (highPart
      (push U.one (lowPart (chopped U.coordinate b.1.isLt.le)))) (by omega)
  | .moment r =>
    if h : r ≤ a.p then
      Signed.extend (U.entries ⟨r,Nat.lt_succ_of_le h⟩ ∘ Fin.cast (span_eq a).symm)
        (Nat.succ_le_succ (width_ok a).2.1)
    else fun _ => U.z

def env : Env Field n k (magnitude a+1) := ⟨U.tape,U.z,U.one,U.fields b⟩

structure Correct (z : ℕ) (x : Bits n) : Prop where
  zero : U.tape.values x U.z = false
  one : U.tape.values x U.one = true
  coord : read U.tape U.coordinate x = z
  moment : ∀ r : Fin (a.p+1), signed a (U.tape.values x ∘ U.entries r) =
    Evaluator.moment S.x S.y a b z r

variable {S b U} {z : ℕ} {x : Bits n} (H : U.Correct S b z x)
include H

theorem held : (U.env b).Holds x (boxLabels z S b) := by
  refine ⟨H.zero,H.one,?_⟩
  intro i
  change (read U.tape (U.fields b i) x:ℤ) ≡ labels b a.p z _ i [ZMOD 2^(magnitude a+1)]
  cases i with
  | low =>
    rw [fields,Operands.pad_read _ _ _ _ _ H.zero,chopped_low,H.coord,labels]
    exact Int.ModEq.refl _
  | pivot =>
    rw [fields,Operands.pad_read _ _ _ _ _ H.zero,high_read,read_push,chopped_low,
      H.coord,H.one,Bool.toNat_true,add_comm 1 _,labels,Band.pivot]
    exact Int.ModEq.refl _
  | moment i =>
    by_cases h : i ≤ a.p
    · rw [fields,dif_pos h,labels,if_pos h]
      refine (Signed.extend_mod _ _ _ _).trans ?_
      change signed a (U.tape.values x ∘ U.entries ⟨i,Nat.lt_succ_of_le h⟩) ≡ _ [ZMOD 2^(magnitude a+1)]
      rw [H.moment]
    · rw [fields,dif_neg h,labels,if_neg h,read_zeros _ _ _ H.zero,Nat.cast_zero]

omit H in
def result (b : Band a.d) (U : Wires a n k) := (division b a.p).compile (U.env b)

theorem correct : Signed.get (U.result b).program (U.result b).digits x =
    logWord S.x S.y a b z :=
  box_exact S b z (held H) (width_ok a).2.2

end Wires
end Fourier.Fmm.Integer.Expression
