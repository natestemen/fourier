import Fourier.IntegerExpression

/-!
# Ring-expression evaluation followed by one signed division

The numerator and denominator are arbitrary shared expressions. Only
their final mathematical values need to fit: the modular ring compiler
may safely discard high carries throughout both evaluations.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.RingTape
open Compare

structure Ratio (α : Type) where
  num : Term α
  den : Term α

namespace Ratio
variable {α : Type} {n k w : ℕ} (q : Ratio α)

def ops := q.num.ops + q.den.ops
def last (w k : ℕ) := Signed.floorEnd (q.den.last w (q.num.last w k)) w

def compile (C : Env α n k (w+1)) : Bundle n (q.last (w+1) k) (w+1) :=
  let u := q.num.compile C
  let D := C.more u (q.num.ge _ _)
  let v := q.den.compile D
  let h := q.den.ge (w+1) (q.num.last (w+1) k)
  Signed.floorWord v.program (lift h D.z) (lift h ∘ u.digits) v.digits

theorem ge (w k : ℕ) : k ≤ q.last w k :=
  ((q.num.ge w k).trans (q.den.ge w _)).trans (Signed.floor_ge _ _)

theorem charge (w k : ℕ) : q.last w k ≤ k + (11*q.ops+19)*w^2 := by
  have hw := Nat.le_self_pow (by decide : 2 ≠ 0) w
  have hu := q.num.charge w k
  have hv := q.den.charge w (q.num.last w k)
  apply (Signed.floor_size _ _).trans
  rw [ops]
  linarith only [hw,hu,hv]

theorem preserves (C : Env α n k (w+1)) : Keeps C.tape (q.compile C).program :=
  ((q.num.preserves C).trans (q.den.preserves _) (q.num.ge _ _)).trans
    (Signed.floor_keeps _ _ _ _) ((q.num.ge _ _).trans (q.den.ge _ _))

theorem result {C : Env α n k (w+1)} {x : Bits n} {s : α → ℤ} (E : C.Holds x s)
    (fit : Signed.Fits w (q.num.eval s))
    (pos : 0 < q.den.eval s) (bound : q.den.eval s < 2^(w+1)) :
    ((q.compile C).number x:ℤ) ≡ (q.num.eval s / q.den.eval s) [ZMOD 2^(w+1)] := by
  let u := q.num.compile C
  let D := C.more u (q.num.ge _ _)
  let v := q.den.compile D
  let h := q.den.ge (w+1) (q.num.last (w+1) k)
  have ED : D.Holds x s := E.more (q.num.ge _ _) (q.num.preserves C)
  have keep : Keeps u.program v.program := q.den.preserves D
  have hz : v.program.values x (lift h D.z) = false := (keep.use h x D.z).trans ED.zero
  have eu : Signed.get v.program (lift h ∘ u.digits) x = q.num.eval s := by
    rw [Signed.kept keep]
    exact Signed.unique (Signed.range _) fit ((Signed.residue _).trans (q.num.modular E))
  have ev : (read v.program v.digits x:ℤ) = q.den.eval s := by
    have e : (read v.program v.digits x:ℤ) ≡ q.den.eval s [ZMOD 2^(w+1)] := q.den.modular ED
    have t : (read v.program v.digits x:ℤ) < 2^(w+1) := by exact_mod_cast value_lt _
    unfold Int.ModEq at e
    rw [Int.emod_eq_of_lt (by omega) t,Int.emod_eq_of_lt pos.le bound] at e
    exact e
  refine (Signed.floor_mod v.program (lift h D.z) (lift h ∘ u.digits) v.digits
    x hz (by omega)).trans ?_
  rw [eu,ev]

theorem decoded {C : Env α n k (w+1)} {x : Bits n} {s : α → ℤ} (E : C.Holds x s)
    (fit : Signed.Fits w (q.num.eval s))
    (pos : 0 < q.den.eval s) (bound : q.den.eval s < 2^(w+1))
    (out : Signed.Fits w (q.num.eval s / q.den.eval s)) :
    Signed.get (q.compile C).program (q.compile C).digits x =
      q.num.eval s / q.den.eval s :=
  Signed.unique (Signed.range _) out ((Signed.residue _).trans (q.result E fit pos bound))

end Ratio
end Fourier.CliffordT.Boolean.Arithmetic.RingTape
