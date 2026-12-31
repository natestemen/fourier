import Fourier.StaircaseStripTableau
import Fourier.StaircaseBody

/-!
# Coherent endpoint images and the two directions of conversion

All entries use a common circuit, regardless of strip size and
orientation. A single application of the global norm estimate suffices,
even when the images use nonorthogonal decompositions into columns.
The adjoint reads the very same words and restores the compact endpoints.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Synthesis Strip Contents FiniteExterior Young

structure Entry (a : Plan) (r b o : ℕ) {l h : ℕ} (f : Fin l ↪ Fin h) where
  m : ℕ
  n : ℕ
  k : ℕ
  lo : Shape m
  hi : Shape n
  mode : Orientation
  valid : StripSeed.Valid mode lo.val hi.val
  len : n = m+k
  base : Tableau lo
  fits : o+hi.val.card+r < 2^a.d
  offset : hi.val.card ≤ o
  room : Diagram.count mode hi.val ≤ r
  bound : k ≤ l
  bits : Bits b
  tape : Tape.words h a.d
  free : ∀ j, tape (f j) = fun _ => false

namespace Entry
variable {a : Plan} {r b o l h : ℕ} {f : Fin l ↪ Fin h} (spare : r < a.K) (X : Entry a r b o f)

def stock (spare : r < a.K) :=
  Diagram.stock X.valid o X.offset a spare X.fits.le

def compact (spare : r < a.K) : State (Tape.wires a b r h) :=
  Tape.frame (X.stock spare) X.bits X.mode X.tape

def expanded (spare : r < a.K) : State (Tape.wires a b r h) :=
  Diagram.expanded X.valid X.len X.base o (X.stock spare) X.bits X.tape (Tape.take f X.bound)

theorem expand (K : Routine) :
    Tape.ideal a b r spare.le f (X.compact spare) = X.expanded spare :=
  Diagram.tableau X.valid X.len X.base o X.bits X.tape X.offset spare X.fits X.room f X.bound X.free K

theorem compress (K : Routine) :
    (Tape.ideal a b r spare.le f).symm (X.expanded spare) = X.compact spare := by
  rw [← expand spare X K,LinearIsometryEquiv.symm_apply_apply]

end Entry

namespace Endpoint
variable {a : Plan} {r b o l h n : ℕ} {f : Fin l ↪ Fin h} {ι : Type} [Fintype ι]
    (spare : r < a.K) (X : ι → Entry a r b o f) (K : Routine)
    {x y : Point n (Tape.wires a b r h)}

def compact (w : ι → ℂ) := ∑ i, w i • (X i).compact spare
def expanded (w : ι → ℂ) := ∑ i, w i • (X i).expanded spare

theorem action (K : Routine) (w : ι → ℂ) :
    Tape.ideal a b r spare.le f (compact spare X w) = expanded spare X w := by
  simp only [compact,expanded,map_sum,map_smul,Entry.expand spare _ K]

structure Images (x y : Point n (Tape.wires a b r h)) where
  weights : Logical n → ι → ℂ
  start : ∀ ψ, x.view ψ = compact spare X (weights ψ)
  finish : ∀ ψ, y.view ψ = expanded spare X (weights ψ)

variable (H : Images spare X x y)
include H in
theorem on_image (K : Routine) (ψ : Logical n) :
    Tape.ideal a b r spare.le f (x.view ψ) = y.view ψ := by
  rw [H.start,action spare X K,H.finish]

def unpack (H : Images spare X x y) : Slot x.view y.view where
  word := Tape.circuit a b r K spare.le f
  error := l*tol a.r
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  clean ψ := by
    have e := Tape.accuracy a b r K spare.le f (x.view ψ)
    rw [on_image spare X H K,x.view.norm_map] at e
    exact e

def pack (H : Images spare X x y) : Slot y.view x.view where
  word := reverse (Tape.circuit a b r K spare.le f)
  error := l*tol a.r
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  clean ψ := by
    rw [eval_reverse,← (eval (Tape.circuit a b r K spare.le f)).isometry.dist_eq,
      LinearIsometryEquiv.apply_symm_apply,dist_comm]
    exact (unpack spare X K H).clean ψ

variable {P : Machine.Program} {cs : List Call} {g time slots w cost p R : ℕ}
    {spec : Requests n (Tape.wires a b r h)} {z : Point n (Tape.wires a b r h)}

include H in
theorem expand (ok : l*tol a.r ≤ tol (localBits n p R))
    (run : Machine.Run P x.pc y.pc ((Tape.circuit a b r K spare.le f).map Machine.token) cost)
    (tail : Body P spec p R y z cs g time slots w) :
    Body P spec p R x z cs ((Tape.circuit a b r K spare.le f).length + g)
      (cost+time) (1+slots) w :=
  .piece (unpack spare X K H) run (by simpa only [Nat.cast_one,one_mul] using ok) tail

include H in
theorem compress (ok : l*tol a.r ≤ tol (localBits n p R))
    (run : Machine.Run P y.pc x.pc
      ((reverse (Tape.circuit a b r K spare.le f)).map Machine.token) cost)
    (tail : Body P spec p R x z cs g time slots w) :
    Body P spec p R y z cs ((Tape.circuit a b r K spare.le f).length + g)
      (cost+time) (1+slots) w := by
  rw [← reverse_length (Tape.circuit a b r K spare.le f)]
  exact .piece (pack spare X K H) run (by simpa only [Nat.cast_one,one_mul] using ok) tail

end Endpoint
end Fourier.Staircase.Peel
