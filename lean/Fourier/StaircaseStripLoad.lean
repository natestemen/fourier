import Fourier.StaircaseStripPack
import Fourier.StaircaseStripWrite
import Fourier.StaircaseStripSigned

/-!
# From empty scratch to the packed mass register

Every reserved wire past the last raw record is zero, exactly as
required by the mass circuit. Neither the loader nor its adjoint
touches the digit being emitted.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Pack
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic FiniteExterior Strip
open Fmm Fmm.Integer Fmm.Shared

private theorem stack {m n t : ℕ} (h : m ≤ n) (g : n ≤ t) (x : Bits m) :
    Source.pad g (Source.pad h x) = Source.pad (h.trans g) x := by
  funext i
  by_cases e : i.val < n
  · simp [Source.pad,e]
  · simp [Source.pad,e,show ¬i.val < m by omega]

private theorem empty {n m r c : ℕ} (x : Bits n) :
    Bank.state c x (fun _ : Fin m => fun _ : Fin r => false) =
      Source.pad (show n ≤ n+c+m*r by omega) x := by
  funext i
  simp [Bank.state,layout,Source.pad,Bank.flatten]

variable (a : Plan)

def width := Raw.length (plan a) (height (plan a))
theorem fit : width a ≤ Device.extent a := by
  unfold width Device.extent Physical.wires MassCircuit.wires Final.inputSize Physical.src
  omega

theorem padded (x : Bits (width a)) :
    Physical.state (plan a) x (fun _ _ => false) = Source.pad (fit a) x := by
  have e {n k : ℕ} (y : Bits n) : cleanTape k y = Source.pad (Nat.le_add_right n k) y := by
    funext i
    simp [cleanTape,Source.pad,layout]
  unfold Physical.state MassCircuit.state MassCircuit.start
  rw [empty,empty,e,stack]
  exact stack _ _ x

theorem room : scratch a ≤ Sample.work a := by
  apply le_trans _ (Sample.shared a)
  simp only [scratch,plan,Fmm.Square.starPlan]
  omega

variable (b r : ℕ)

def jobs (j : Fin (2^height (plan a))) := job a b r j.val

def loader : Circuit (Signed.wires a b r) :=
  place (Write.wiring (plan a).d (room a) (fit a))
    (Bank.circuit (jobs a b r) (fun j => job_fits a b r j.val))

theorem count : (loader a b r).length ≤ 10^7*a.K*(plan a).D^2 := by
  rw [loader,place_length]
  apply (Bank.gates _ _).trans
  suffices ∀ p : Plan, 2^height p*(30*(0+5*p.d+p.d)+Raw.size p) ≤
      10^7*p.K*p.D^2 from this (plan a)
  intro p
  have size : 30*(0+5*p.d+p.d)+Raw.size p ≤ 2000000*p.D^2 := by
    have h := p.depth
    have g := p.word_bound
    have t : p.D ≤ p.D^2 := Nat.le_self_pow (by decide) _
    rw [Raw.size,span_eq]
    omega
  have e := Nat.mul_le_mul (capacity p).2 size
  linarith only [e,Nat.zero_le (p.K*p.D^2)]

variable {a b r} (D : Stock a r) (p : Bits b) (s : Orientation)

theorem oracle : Bank.answer (jobs a b r) (Record.bits D p s) (fun _ _ => false) = bank D := by
  funext j l
  simp only [Bank.answer,jobs,Program.addAnswer,Bool.false_xor,job_ok]
  rfl

def clean (v : Bits (plan a).d) :=
  Device.frame (Record.bits D p s) v (fun _ : Fin (Device.extent a) => false)

theorem load (v : Bits (plan a).d) :
    eval (loader a b r) (clean D p s v) = Signed.live D p s v := by
  have h := Bank.clean (jobs a b r) (fun j => job_fits a b r j.val)
    (Record.bits D p s) (fun _ _ => false)
  rw [oracle,Bank.state,Bank.state,← agree D] at h
  have e := Write.run (room a) (fit a) (Record.bits D p s) v _ _ _ h
  have zero : Source.pad (fit a)
      (Bank.flatten (fun _ : Fin (2^height (plan a)) => fun _ : Fin (Raw.size (plan a)) => false)) =
      fun _ => false := by funext j; simp [Source.pad,Bank.flatten]
  rw [zero,← padded] at e
  exact e

end Fourier.Staircase.Peel.Pack
