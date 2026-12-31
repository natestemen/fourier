import Fourier.StaircasePortEngine
import Fourier.StaircaseExchangeProcessor
import Fourier.StaircaseExchangeIdle

/-!
# The empty occupation is a real idle column

A padded step uses a one-node geometry and empty occupation. The
two phase tests return false. Its operator error is still charged
as a complete application of the public walk.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Phase
open CliffordT Cauchy Cauchy.Far Exterior.Batch Exchange.Hardware.Idle

variable (a : FiniteExterior.Plan)

def dry : Bits (base a) :=
  Fin.append (Fin.append (seat a (room a) (fun _ => false)) (Compact.input (single a)))
    (fun _ : Fin (aux a) => false)

def blank := Source.pad (fit a) (dry a)

private theorem occupied_at (x : Bits (2^a.height)) (r : Bits (Compact.bits a))
    (p : Bits (aux a)) (i : Fin (2^a.height)) :
    Fin.append (Fin.append (seat a (room a) x) r) p (occupiedRef a i) = x i := by
  simp only [occupiedRef,Fin.append_left,at_pin]

theorem empty_at (i : Fin (2^a.height)) : (live a i).eval (dry a) = false := by
  rw [live,Compact.Form.eval_pin,dry]
  exact occupied_at a (fun _ => false) _ _ i

theorem uncharged (out : Bool) : Particle.sign ((test a out).eval (dry a)) = 1 := by
  let e : Fin 0 → Fin (2^a.height) := Fin.elim0
  have st : StrictMono e := fun i => Fin.elim0 i
  have m (i : Fin (2^a.height)) : (live a i).eval (dry a) = mask e i := by
    rw [empty_at]
    simp [mask]
  rw [test,formula_eval _ _ _ _ _ _ st m]
  simp [fee]

def idlePort : State (Compact.qubits a) :=
  Compact.port a (Compact.input (single a))
    (Antisym.sector a (Deck.capacity a) (Star.cap (single a)) (Nat.zero_le _) vacuum)

theorem empty_prepared (out : Bool) :
    eval (transfer a out) (ket (blank a)) = keep a (fun _ => false) (idlePort a) := by
  rw [transfer,eval_append,blank,pulse_at,uncharged,one_smul]
  have e : occupied a (Star.cap (single a)) zero = fun _ => false := by
    funext j
    simp [occupied,mask]
  rw [idlePort,vacuum,Sweep.Marks.sector_basis,← ket,Compact.port_basis]
  have u := unsigned (Star.cap (single a)) (Nat.zero_le _) zero
    (Compact.input (single a)) (fun _ => false)
  rw [e] at u
  exact u

variable (K : Synthesis.Routine)

set_option maxHeartbeats 1600000 in
theorem idle_error : dist (eval (Compact.word a K) (idlePort a)) (idlePort a) ≤ tol a.r := by
  have t : Compact.Terminal (Fin 0) :=
    Compact.terminal (fun i => Fin.elim0 i) (fun i => Fin.elim0 i)
  rw [idlePort,Compact.distance (single a) t]
  have u := Exchange.OpenRun.empty_error a K 1
  rw [Exchange.OpenRun.empty_norm,norm_one,mul_one,Exchange.OpenRun.empty,one_smul,
    Exchange.OpenRun.bare,Exchange.Hardware.Idle.standby] at u
  exact u

theorem idle : dist (eval (word a K) (ket (blank a))) (ket (blank a)) ≤ tol a.r := by
  rw [word,eval_append,eval_reverse,← (eval (transfer a true)).isometry.dist_eq
    ((eval (transfer a true)).symm _) _,LinearIsometryEquiv.apply_symm_apply,eval_append,
    empty_prepared,empty_prepared,wrap_run,dist_eq_norm_sub,← map_sub,LinearIsometry.norm_map,
    ← dist_eq_norm_sub]
  exact idle_error a K

def processor {m N : ℕ} (small : m ≤ 2*N) (p r : ℕ) (K : Synthesis.Routine) :
    Exchange.OpenRun.Processor m N p r (wires (Sweep.allocation N p r m)) where
  word := word _ K
  engine S := S.compact small p r K
  common _ := rfl
  blank := ket (blank _)
  unit := (EuclideanSpace.basisFun _ ℂ).norm_eq_one _
  idle := idle _ K

end Fourier.Staircase.Port.Phase
