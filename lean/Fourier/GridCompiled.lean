import Fourier.GridTape

/-!
# Resource and channel consequences for a compiled grouped grid

All physical statements concern the single flattened list of
Clifford+T gates and its literal adjoint. The local implementations
of the passes and their recursive bills are inputs. There is no
additional hypothesis about global columns, sector promises, or
linearity of the resulting physical circuit.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Tape.Passes
open Young Hybrid Layout CliffordT TraceChannel Observable

variable {n b q : ℕ} {s : Strip.Orientation} {R : Type} [Fintype R]
    {T : Tape n b q s R} {sch : Schedule b} {small : n ≤ b} (z : T.Passes sch small)

def circuit := z.segment.emit

theorem basis : BasisProof z.segment.trace T.start T.finish (Young.column (canonical n)) := by
  refine ⟨z.segment.linear, fun i => (z.segment.contract _).1, fun i => ?_⟩
  rw [(z.segment.contract _).2, ← unitary_basis]
  rfl

variable {ε A B : ℝ} {peak : ℕ} {groups : List (List (Step (CliffordT.State q)))}

def Charged (ε A B : ℝ) (peak : ℕ) (groups : List (List (Step (CliffordT.State q)))) :=
  q ≤ peak ∧ Billed n (bits ε) A B (fun _ => 1) [⟨.grid,n⟩] groups [] z.segment.trace peak

theorem compiled (ha : 0 ≤ A) (hb : 0 ≤ B) (he : 0 < ε)
    (bill : z.Charged ε A B peak groups) :
    (z.circuit.length : ℝ) ≤ 32 * (n:ℝ)^(3/2 : ℝ) * (gateConstant A * logCost n (bits ε) 7) ∧
    (CliffordT.reverse z.circuit).length = z.circuit.length ∧
    (q : ℝ) ≤ 30 * n * (spaceConstant B * logCost n (bits ε) 6) ∧
    (∀ x, dist (eval z.circuit (T.start x)) (T.finish (Young.unitary (canonical n) x))
      ≤ ε/2 * ‖x‖) ∧
    ∀ y, dist (eval (CliffordT.reverse z.circuit) (T.finish y))
      (T.start ((Young.unitary (canonical n)).symm y)) ≤ ε/2 * ‖y‖ := by
  obtain ⟨g,r,w,e⟩ := z.segment.issued (batched_accuracy ha hb he bill.2)
  refine ⟨g,r,(Nat.cast_le.mpr bill.1).trans w,fun x => (e x).1,fun y => ?_⟩
  obtain ⟨x,rfl⟩ := (Young.unitary (canonical n)).surjective y
  rw [LinearIsometryEquiv.symm_apply_apply,LinearIsometryEquiv.norm_map]
  exact (e x).2

theorem diamond_bounds {ι F : Type} [Fintype ι] [NormedAddCommGroup F] [InnerProductSpace ℂ F]
    [FiniteDimensional ℂ F] [CompleteSpace F] (split : CliffordT.State q →ₗᵢ[ℂ] WithWork ι F)
    (ha : 0 ≤ A) (hb : 0 ≤ B) (he : 0 < ε) (bill : z.Charged ε A B peak groups) :
    DiamondLE ι (split.comp ((eval z.circuit).toLinearIsometry.comp T.start))
      (split.comp T.goal) ε ∧
    DiamondLE ι (split.comp ((eval (CliffordT.reverse z.circuit)).toLinearIsometry.comp T.finish))
      (split.comp (T.start.comp (Young.unitary (canonical n)).symm.toLinearIsometry)) ε := by
  obtain ⟨_,_,_,forward,backward⟩ := z.compiled ha hb he bill
  constructor
  · apply diamond ι he.le
    intro x
    exact (split.isometry.dist_eq _ _).le.trans (forward x)
  · apply diamond ι he.le
    intro y
    exact (split.isometry.dist_eq _ _).le.trans (backward y)

end Fourier.RectangleSchedule.UnitGrid.Chunks.Tape.Passes
