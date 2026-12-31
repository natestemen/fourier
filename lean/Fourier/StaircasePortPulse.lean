import Fourier.StaircasePortAction

/-!
# Exact coherent sign word

The input tape contains occupation, geometry and parity records.
The two constants, intermediate bits and final parity are computed,
the parity receives one Z, and all computed bits are erased.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic
open Cauchy.Compact Cauchy.Compact.Form

namespace Literal
variable {n : ℕ} (pin : Fin n) (f : Form (Fin n))

def seedProgram : Program n 2 := seed .nil pin

def environment : Env (Fin n) (seedProgram pin) where
  source i := i.castAdd 2
  const b := if b then oneRef n else zeroRef n
  valid x b := by
    cases b
    · exact seed_zero _ _ _
    · exact seed_one _ _ _

theorem initial (x : Bits n) : (environment pin).atBits x = x :=
  funext fun i => seed_keeps .nil pin x i (i.castAdd 2) rfl

def program := emit f (seedProgram pin) (environment pin)

variable {q : ℕ} (enough : n + (program pin f).last ≤ q)
def word : Circuit q :=
  Source.phaseWord (program pin f).tape enough (program pin f).out

theorem price : (word pin f enough).length = 2*(program pin f).tape.cost + 1 :=
  Source.phaseWord_price _ _ _

theorem action (x : Bits n) (h : n ≤ q) :
    eval (word pin f enough) (Exterior.Batch.ket (Source.pad h x)) =
      Particle.sign (f.eval x) • Exterior.Batch.ket (Source.pad h x) := by
  have e := Source.phaseWord_basis (program pin f).tape enough
    (program pin f).out x h
  have answer : (program pin f).tape.values x (program pin f).out = f.eval x :=
    ((program pin f).correct x).trans (congrArg (fun y => f.eval y) (initial pin x))
  rw [Source.embed_basis,answer] at e
  refine e.trans ?_
  cases h : f.eval x <;> simp [Particle.sign]

end Literal

variable (a : FiniteExterior.Plan) (out : Bool)

def spare := 18*a.K
def wires := base a + spare a

theorem scratch : (Literal.program (verticalRef a) (test a out)).last ≤ spare a := by
  have le : 2^a.height ≤ 2*a.K := a.overhead
  have p := a.positive
  have h := (Literal.program (verticalRef a) (test a out)).price
  have := test_price a out
  unfold spare
  omega

def fit : base a ≤ wires a := Nat.le_add_right _ _

def sufficient : base a + (Literal.program (verticalRef a) (test a out)).last ≤ wires a :=
  Nat.add_le_add_left (scratch a out) _

abbrev pulse : Circuit (wires a) :=
  Literal.word (verticalRef a) (test a out) (sufficient a out)

theorem pulse_cost : (pulse a out).length ≤ 600*a.K := by
  rw [pulse,Literal.price]
  have := (Literal.program (verticalRef a) (test a out)).tape.cost_le
  have := scratch a out
  have := a.positive
  unfold spare at *
  omega

theorem pulse_at (x : Bits (base a)) :
    eval (pulse a out) (Exterior.Batch.ket (Source.pad (fit a) x)) =
      Particle.sign ((test a out).eval x) • Exterior.Batch.ket (Source.pad (fit a) x) :=
  by
    unfold pulse
    exact Literal.action (verticalRef a) (test a out) (sufficient a out) x (fit a)

end Fourier.Staircase.Port.Phase
