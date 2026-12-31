import Fourier.StaircaseSweepCache
import Fourier.StaircaseExchangeRelabel

/-!
# Reversible updates of selected fields

A program is a list of Boolean writers and erasures. Its specification
talks only about strings. The two directions share the same Boolean
calculation. Arbitrarily many updates can reuse the same scratch wires.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT Exterior.Batch Exchange.OpenRun.Padding RectangleSchedule RectangleSchedule.Geometry

inductive Update (n : ℕ) where
  | skip
  | write {d : ℕ} {dest : Fin d ↪ Fin n} (job : Writer dest)
  | erase {d : ℕ} {dest : Fin d ↪ Fin n} (job : Writer dest)
  | seq (first next : Update n)

namespace Update
variable {n : ℕ}

def Maps : Update n → Bits n → Bits n → Prop
  | .skip,x,y => x = y
  | .write A,x,y => A.From x y
  | .erase A,x,y => A.From y x
  | .seq A B,x,y => ∃ u, A.Maps x u ∧ B.Maps u y

def program : Update n → Circuit n
  | .skip => []
  | .write A => A.circuit
  | .erase A => reverse A.circuit
  | .seq A B => A.program ++ B.program

def cost : Update n → ℕ
  | .skip => 0
  | .write (d := d) A => 30*A.job.size+d
  | .erase (d := d) A => 30*A.job.size+d
  | .seq A B => A.cost+B.cost

theorem length (U : Update n) : U.program.length ≤ U.cost := by
  induction U with
  | skip => simp [program,cost]
  | write A => exact A.gates
  | erase A => rw [program,reverse_length]; exact A.gates
  | seq A B ih ik =>
    rw [program,List.length_append]
    exact Nat.add_le_add ih ik

theorem run (U : Update n) {x y : Bits n} (h : U.Maps x y) :
    eval U.program (ket x) = ket y := by
  induction U generalizing x y with
  | skip => simp [program,show x = y from h]
  | write A => exact A.from_at h
  | erase A =>
    rw [program,eval_reverse,← A.from_at (show A.From y x from h),
      LinearIsometryEquiv.symm_apply_apply]
  | seq A B ih ik =>
    obtain ⟨u,p,q⟩ := h
    rw [program,eval_append,ih p,ik q]

end Update

variable {m b r q : ℕ} {g : Geometry}

structure Motion (V : Cache m) (b r q : ℕ) (g : Geometry) where
  update : ∀ {a cs}, Ready r q a cs → ℕ → Update (Site.fullSize b m)
  correct : ∀ {a cs} (av : Ready r q a cs) (i : ℕ), i < r+q → ∀ x : g.Cut a cs,
    (update av i).Maps (V.label b i x) (V.label b (i+1) x)

namespace Motion
variable {V : Cache m} (U : Motion V b r q g)

def edges : EdgeWord V b r q g where
  word av i := (U.update av i).program
  step av i h x := (U.update av i).run (U.correct av i h x)

theorem price {H : ℕ} (h : ∀ {a cs} (av : Ready r q a cs) (i : ℕ), i < r+q →
    (U.update av i).cost ≤ H) : U.edges.Bounded H :=
  fun av i hi => (U.update av i).length.trans (h av i hi)

end Motion
end Fourier.Staircase.Sweep.Mobile
