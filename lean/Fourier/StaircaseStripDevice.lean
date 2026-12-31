import Fourier.StaircaseStripPlace
import Fourier.StaircaseSwitch

/-!
# Load, sample, and erase

The word below uses only the public width, precision plan, and one-qubit
synthesis routine. It does not depend on the selector used in the proof.
The prefix can contain the mutable strip and arbitrary other registers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel.Device
open CliffordT CliffordT.Digit CliffordT.Synthesis CliffordT.Rotation
open Fmm Fmm.Shared Fmm.Integer FiniteExterior

variable (a : Plan) (b : ℕ) (K : Routine)
def extent := Physical.wires (plan a)
def wires := Sample.chip a (b+extent a)
def install : Circuit (wires a b) :=
  place (Column.field b (extent a) (plan a).d (Sample.work a))
    (MassCircuit.install (Physical.src (plan a)) (height (plan a)))

def core : Circuit (wires a b) :=
  (Sample.query (a := a) (Column.line b (extent a))).circuit K (Column.line _ _)

def word := install a b ++ core a b K ++ reverse (install a b)
def cost := 2 * (10^24*(plan a).K*(plan a).D^6) +
  (plan a).d * Tree.Lookup.levelPrice (plan a) K (Sample.size a)
def error := ((plan a).d:ℝ)*Fmm.Gate.allowance (plan a)

variable {a b} {r : ℕ} (site : Bits b → Option (Stock a r))

def specification : Unitary (wires a b) :=
  (Sample.chart (Column.line b (extent a))
    (fun p => site (Column.headWord p))).reference (Column.line _ _)

def target : Unitary (wires a b) :=
  ((eval (install a b)).trans (specification site)).trans (eval (install a b)).symm

theorem physical :
    Block (b+extent a+(plan a).d) (Sample.work a) (core a b K) (specification site)
      (error a) ((plan a).d * Tree.Lookup.levelPrice (plan a) K (Sample.size a)) :=
  (Sample.chart (Column.line b (extent a))
    (fun p => site (Column.headWord p))).compiled _ K

private theorem surround {d : ℕ} (u v : Circuit d) (U : Unitary d) (δ : ℝ)
    (h : ‖op (eval v) - op U‖ ≤ δ) :
    Switch.Close (u ++ v ++ reverse u) (((eval u).trans U).trans (eval u).symm) δ := by
  intro ψ
  rw [eval_append,eval_reverse,eval_append]
  change dist ((eval u).symm _) ((eval u).symm _) ≤ _
  rw [(eval u).symm.isometry.dist_eq,← (eval u).norm_map ψ,dist_eq_norm]
  exact ContinuousLinearMap.le_of_opNorm_le _ h _

theorem close : Switch.Close (word a b K) (target site) (error a) :=
  surround _ _ _ _ (physical K site).error

theorem price (a : Plan) (b : ℕ) : (word a b K).length ≤ cost a K := by
  have h := (physical K (fun _ : Bits b => (none : Option (Stock a 0)))).price
  have hn : (install a b).length ≤ 10^24*(plan a).K*(plan a).D^6 := by
    rw [install,place_length]
    exact (MassCircuit.install_price _ _).trans (Physical.gates _)
  rw [word,cost,List.length_append,List.length_append,reverse_length]
  rw [Nat.add_right_comm,two_mul]
  exact Nat.add_le_add (Nat.add_le_add hn hn) h

variable (D : Stock a r) (p : Bits b) (v : Bits (plan a).d)

def frame (t : Bits (extent a)) : State (wires a b) :=
  ket (Sample.work a) (Fin.append (Fin.append p t) v) false

theorem load : eval (install a b) (frame p v D.start) = frame p v D.ready :=
  Column.placed _ p D.start D.ready v (MassCircuit.install_eq _ _ D.raw)

theorem unload : (eval (install a b)).symm (frame p v D.ready) = frame p v D.start := by
  rw [← load,(eval (install a b)).symm_apply_apply]

def label (i : D.lines.Active) : Bits (plan a).d := address (D.lines.square a D.fits) i

theorem emit (K : Routine) (name : site p = some D)
    {k : ℕ} {w : Fin (k+1) → ℕ} (z : D.lines.Lists w) (o : ℕ) :
    target site (frame p (fun _ => false) D.start) =
    ∑ i : D.lines.Active, ((Real.sqrt (mass (Lines.labels o w) (z.rank i)) /
      Real.sqrt ((k:ℝ)+1) : ℝ) : ℂ) • frame p (label D i) D.start := by
  have named : site (Column.headWord (Fin.append p D.ready)) = some D :=
    (congrArg site ((Column.split _ _ _).mp rfl).1).trans name
  have loaded : Fin.append p D.ready ∘ Column.line b _ = D.ready :=
    ((Column.split _ _ _).mp rfl).2
  have inner : specification site (frame p (fun _ => false) D.ready) =
      ∑ i : D.lines.Active, ((Real.sqrt (mass (Lines.labels o w) (z.rank i)) /
        Real.sqrt ((k:ℝ)+1) : ℝ) : ℂ) • frame p (label D i) D.ready :=
    Sample.sample (Column.line b (extent a)) (fun q => site (Column.headWord q)) D _
      named loaded z K o
  rw [target,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    load,inner,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,unload]

end Fourier.Staircase.Peel.Device
