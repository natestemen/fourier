import Fourier.StaircaseSwitchBank
import Fourier.StaircaseBody

/-!
# Using a whole bank of switches inside the recursive circuit

The same word works on every coherent control and tableau. A caller
identifies its two ideal boundaries and provides a run of the classical
program which produces the literal word or its adjoint. Both directions
charge exactly one approximation slot per switch.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Synthesis

variable {r N m : ℕ} (n t : ℕ) (K : Routine) (ls : List (Link r N))

structure Images (a b : Point m (wires n t r N)) where
  amplitudes : Logical m → Values r N
  input : ∀ ξ, a.view ξ = encode n t (amplitudes ξ)
  output : ∀ ξ, b.view ξ = encode n t (act (product ls) (amplitudes ξ))

variable {a b : Point m (wires n t r N)}

def slot (cap : N ≤ n) (h : Images n t ls a b) : Slot a.view b.view where
  word := program n t K ls
  error := ls.length * tol t
  nonneg := mul_nonneg (by positivity) (tol_nonneg _)
  clean := by
    intro ξ
    have ok := accuracy n t K ls (a.view ξ)
    rw [a.view.norm_map,h.input,target_eq n t K ls cap,← h.output] at ok
    rw [h.input]
    exact ok

private def undo {d : ℕ} {x y : Point m d} (job : Slot x.view y.view) : Slot y.view x.view where
  word := reverse job.word
  error := job.error
  nonneg := job.nonneg
  clean := by
    intro ξ
    rw [eval_reverse,← (eval job.word).isometry.dist_eq,
      LinearIsometryEquiv.apply_symm_apply,dist_comm]
    exact job.clean ξ

variable {p R g time M w cost : ℕ} {P : Machine.Program} {cs : List Call}
    {spec : Requests m (wires n (localBits m p R) r N)}
    {x y z : Point m (wires n (localBits m p R) r N)}

theorem piece (cap : N ≤ n) (h : Images n (localBits m p R) ls x y)
    (run : Machine.Run P x.pc y.pc ((program n (localBits m p R) K ls).map Machine.token) cost)
    (tail : Body P spec p R y z cs g time M w) :
    Body P spec p R x z cs ((program n (localBits m p R) K ls).length + g)
      (cost+time) (ls.length+M) w :=
  .piece (slot n _ K ls cap h) run le_rfl tail

theorem uncompute (cap : N ≤ n) (h : Images n (localBits m p R) ls y x)
    (run : Machine.Run P x.pc y.pc
      ((reverse (program n (localBits m p R) K ls)).map Machine.token) cost)
    (tail : Body P spec p R y z cs g time M w) :
    Body P spec p R x z cs ((program n (localBits m p R) K ls).length + g)
      (cost+time) (ls.length+M) w := by
  rw [← reverse_length (program n (localBits m p R) K ls)]
  exact .piece (undo (x := y) (y := x) (slot n _ K ls cap h)) run le_rfl tail

end Fourier.Staircase.Switch.Bank
