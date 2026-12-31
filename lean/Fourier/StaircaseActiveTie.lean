import Fourier.StaircaseActivePanel
import Fourier.StaircaseExchangeHardware

/-!
# A virtual cut at fixed endpoints

The unresolved operation in the center is the ordinary exchange on
the active row subwords. Its basis amplitudes are specified separately
from the Clifford sign. All spectator coordinates remain explicit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open CliffordT RectangleSchedule RectangleSchedule.Geometry Inbound Young.Cut.Panel

structure Tie (m c q : ℕ) where
  count : ℕ
  source : View m c q count
  target : View m c q count
  plan : Plan count
  first : plan.a = 0
  last : plan.c = count
  split : source.lo = plan.b
  start : target.lo = source.hi
  stop : target.hi = source.lo
  left : source.geom.left = target.geom.left
  right : source.geom.right = target.geom.right

namespace Tie
variable {m c q : ℕ} (T : Tie m c q)

theorem rest : T.source.hi = T.count-T.plan.b := by
  have := T.source.rows
  have := T.split
  omega

theorem low : T.plan.b ≤ c := T.split.symm.le.trans T.source.low
theorem high : T.count-T.plan.b ≤ c := T.rest.symm.le.trans T.source.high

abbrev Start := T.source.Start
abbrev Finish := T.target.Start

def live (i : T.Start) (j : T.Finish) :=
  identical i j ∧ Transit T.plan i.bits j.bits 0 q

def row (b x : ℕ) (f : T.Start → ℂ) (i : T.Start) (j : T.Finish) :=
  if T.live i j then
    f i * rowKernel i j T.left (Compressed.subword _ b x) T.plan
  else 0

def stage (b x : ℕ) (f : T.Start → ℂ) (j : T.Finish) := ∑ i, T.row b x f i j

def term (b x : ℕ) (f : T.Start → ℂ) (i : T.Start) (j : T.Finish) :=
  f i * Compressed.coefficient T.left b x c T.plan i j

def center (b x : ℕ) (f : T.Start → ℂ) (j : T.Finish) := ∑ i, T.term b x f i j

theorem row_sign (b x : ℕ) (f : T.Start → ℂ) (i : T.Start) (j : T.Finish) :
    hitPhase T.plan i.bits 0 q * T.row b x f i j = T.term b x f i j := by
  rw [term,Compressed.coefficient,Pending.matrix_entry _ _ _
    T.first T.last T.low T.high,row,live]
  split_ifs <;> simp_all [mul_left_comm]

theorem center_eq (b x : ℕ) (f : T.source.geom.Ends × T.Start → ℂ) (e : T.target.geom.Ends) :
    T.center b x (fun i => f (Packet.ends T.left.symm T.right.symm e,i)) =
      fun j => Compressed.cut (g := T.source.geom) (h := T.target.geom)
        T.left T.right b x c T.plan f (e,j) := rfl

end Tie
end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
