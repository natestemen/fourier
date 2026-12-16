import Fourier.SingletonRunRanks

/-!
# Restriction of the line characters to surviving letters

A complete side varies one tableau and leaves its opposite leg and both
outer paths fixed. Restriction to a subinterval therefore satisfies all
hypotheses of the compacted kernel identity. The resulting character is
the original horizontal or vertical phase on every surviving swap.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Strip Young Contents Young.StripSeed Layout

variable {n b k d a : ℕ} {s : Orientation} {ν : Shape d} {W : Window n b}
    {c : Bool} {Y : W.place.Exit s} {V : Tableau ν} {μ : Shape (W.top Y)}

structure Leg (W : Window n b) (c : Bool) (Y : W.place.Exit s) (V : Tableau ν)
    (μ : Shape (W.top Y)) where
  start : d = W.legRank c Y 0
  x : Extensions V μ → W.LabelAt s
  bits : ∀ T S, (x T).bits = (x S).bits
  chain : ∀ T i, i ≤ W.spanN c →
    (W.face c s (x T)).shape (n-((W.side c).lo+i)+W.height c) =
      path T.val (W.legRank c Y i)
  away : ∀ T S i, i ≤ n-(W.side c).hi+W.height c ∨ n-(W.side c).lo+W.height c ≤ i →
    (W.face c s (x T)).shape i = (W.face c s (x S)).shape i

namespace Leg
variable (L : W.Leg c Y V μ) (U : Slots n k) (h : W.Inside c U)

private theorem outside_line (T S : Extensions V μ)
    (e : ∀ i ≤ W.top Y, i ≤ (W.survivors c Y U h).p 0 ∨
      (W.survivors c Y U h).p k ≤ i → path T.val i = path S.val i)
    (i : ℕ) (hi : i ≤ n-(U.offset+k)+W.height c ∨ n-U.offset+W.height c ≤ i) :
    (W.face c s (L.x T)).shape i = (W.face c s (L.x S)).shape i := by
  by_cases out : i ≤ n-(W.side c).hi+W.height c ∨ n-(W.side c).lo+W.height c ≤ i
  · exact L.away T S i out
  have cap : (W.side c).hi ≤ n := by cases c;exact W.legal.xr;exact W.legal.yr
  obtain ⟨lo,up⟩ := h
  let t := n+W.height c-i-(W.side c).lo
  have bound : t ≤ W.spanN c := by unfold t spanN;omega
  have pos : i = n-((W.side c).lo+t)+W.height c := by unfold t;omega
  rw [pos,L.chain T _ bound,L.chain S _ bound]
  apply e _ (W.leg_le c Y bound)
  rcases hi with hi | hi
  · right;exact W.leg_mono c Y (show U.offset-(W.side c).lo+k ≤ t by unfold t;omega)
  · left;exact W.leg_mono c Y (show t ≤ U.offset-(W.side c).lo+0 by unfold t;omega)

def restrict (L : W.Leg c Y V μ) (U : Slots n k) (h : W.Inside c U) :
    W.LineFiber c U s V μ where
  rank := W.survivors c Y U h
  base := L.start.trans_le (W.leg_mono c Y (Nat.zero_le _))
  x := L.x
  bits := L.bits
  reads := by
    intro T t ht
    obtain ⟨lo,hi⟩ := h
    have bnd : U.offset-(W.side c).lo+t ≤ W.spanN c := by unfold spanN;omega
    have e := L.chain T _ bnd
    rw [show (W.side c).lo+(U.offset-(W.side c).lo+t) = U.offset+t by omega] at e
    exact e
  exterior := L.outside_line U h


theorem run_action (sch : Schedule b) (z : W.MemoryAt c) (hz : W.file (W.key c) = some z)
    {v : W.Source s} (hv : W.Signed s v) (y : Tableau μ → ℂ)
    (onFiber : ∀ S, y S.val = W.ordinary s v (L.x S))
    (off : ∀ S, ¬ Extends V S → y S = 0)
    (ha : a < W.runs c) (i j : Fin (W.top Y)) (lo : W.runRank c Y z a ≤ i.val)
    (hi : j.val < W.runRank c Y z (a+1)) (lt : i.val < j.val)
    (T : Tableau μ) :
    (∑ S, ((representation _).rep μ (Equiv.swap i j) T S : ℂ) * y S) =
      ((W.orient c).phase : ℂ) * y T := by
  obtain ⟨r,t,left,right⟩ := W.run_line c z sch hz ha
  let A := W.lineAt c sch z r t
  let h := W.line_inside c sch z r hz t
  let F := L.restrict A h
  let k := Reading.length (W.orient c) (Reading.tile z.1 (W.tag c r)).val t
  have low : F.rank.p 0 = W.runRank c Y z a := by
    apply congrArg (W.legRank c Y)
    change (W.lineAt c sch z r t).offset - (W.side c).lo + 0 = _
    omega
  have high : F.rank.p k = W.runRank c Y z (a+1) := by
    apply congrArg (W.legRank c Y)
    change (W.lineAt c sch z r t).offset - (W.side c).lo + k = _
    unfold k;omega
  obtain ⟨u,hu⟩ := (F.rank.range_iff i).mpr ⟨low.trans_le lo,lt.trans (hi.trans_eq high.symm)⟩
  obtain ⟨w,hw⟩ := (F.rank.range_iff j).mpr ⟨low.trans_le (lo.trans lt.le),hi.trans_eq high.symm⟩
  have ne : u ≠ w := fun e => (ne_of_lt (show i < j from lt)) (hu.symm.trans
    ((congrArg F.rank.interval.slot e).trans hw))
  have sig := W.physical_signed c sch z r hz t (F.rank.transpose u w) hv
  rw [F.rank.transpose_phase (W.orient c) ne,← W.at_exit c s _ h] at sig
  have e := F.eigen h u w (W.ordinary s v) y onFiber off sig T
  rw [LineFiber.group,LineFiber.letter,LineFiber.letter,hu,hw] at e
  exact e

end Leg
end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
