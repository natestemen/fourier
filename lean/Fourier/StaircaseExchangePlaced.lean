import Fourier.StaircaseExchangeArrayPanel
import Fourier.CliffordPlacement

/-!
# Placement of the pending circuit among the spectator registers

The spectator words need not be distinct. The proof works by slicing
the actual Clifford word and using the exact sign on each coordinate.
Thus it applies after an active operation that has changed the Young
amplitudes while preserving the hits.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Exchange.Pending
open CliffordT RectangleSchedule RectangleSchedule.Geometry Young.Cut.Panel

variable {n c q r : ℕ} {l : List RectangleSchedule.Cell}
    (w : Fin (size (c*q)) ↪ Fin n) (Z : Plan r) (U : BitTable l)
    (first : Z.a = 0) (last : Z.c = r) (lcap : Z.b ≤ c) (rcap : r-Z.b ≤ c)

include first last lcap rcap in
theorem placed_apply (t : Bits n) (u : State n) :
    eval (place w (word c q)) u (fill w t (moved c q Z U)) =
      hitPhase Z U 0 q * u (fill w t (input c q Z U)) := by
  have eq := applied Z U first last lcap rcap (slice w t u)
  rw [← slice_eval] at eq
  exact eq

include first last lcap rcap in
theorem placed_clean (t : Bits n) (a : ℂ) :
    eval (place w (word c q)) (EuclideanSpace.single (fill w t (input c q Z U)) a) =
      EuclideanSpace.single (fill w t (moved c q Z U)) (hitPhase Z U 0 q * a) := by
  refine ext_inner_right ℂ fun y => ?_
  obtain ⟨u,rfl⟩ := (eval (place w (word c q))).surjective y
  rw [LinearIsometryEquiv.inner_map_map,EuclideanSpace.inner_single_left,
    EuclideanSpace.inner_single_left,placed_apply w Z U first last lcap rcap,map_mul]
  rw [mul_comm _ (conj a),mul_assoc,← mul_assoc (conj _) (hitPhase _ _ _ _),
    unit_charge,one_mul]

/-- The part of the active output that determines the pending action.
Everything on the other wires is allowed to depend on the same label. -/
structure Packet (ι : Type) (n c q : ℕ) where
  wires : Fin (size (c*q)) ↪ Fin n
  width : ι → ℕ
  plan : ∀ i, Plan (width i)
  first : ∀ i, (plan i).a = 0
  last : ∀ i, (plan i).c = width i
  lcap : ∀ i, (plan i).b ≤ c
  rcap : ∀ i, width i - (plan i).b ≤ c
  cells : ι → List RectangleSchedule.Cell
  table : ∀ i, BitTable (cells i)
  context : ι → Bits n
  amp : ι → ℂ

namespace Packet
variable {ι : Type} [Fintype ι] (p : Packet ι n c q)

def before : State n :=
  ∑ i, EuclideanSpace.single (fill p.wires (p.context i) (input c q (p.plan i) (p.table i))) (p.amp i)

def after : State n :=
  ∑ i, EuclideanSpace.single (fill p.wires (p.context i) (moved c q (p.plan i) (p.table i)))
    (hitPhase (p.plan i) (p.table i) 0 q * p.amp i)

def circuit : Circuit n := place p.wires (word c q)

theorem exact : eval p.circuit p.before = p.after := by
  rw [before,after,circuit,map_sum]
  exact Finset.sum_congr rfl fun i _ =>
    placed_clean _ _ _ (p.first i) (p.last i) (p.lcap i) (p.rcap i) _ _

omit [Fintype ι] in
theorem gates : p.circuit.length = q*(7*c+5) := by rw [circuit,place_length,word_cost]

theorem norm : ‖p.after‖ = ‖p.before‖ := by rw [← p.exact,LinearIsometryEquiv.norm_map]

end Packet
end Fourier.Staircase.Exchange.Pending
