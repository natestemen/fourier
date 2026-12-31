import Fourier.StaircaseActiveExpansion
import Fourier.OpenLaneIncidence

/-!
# Reading the two active lengths from pending hits

The reduced plan uses cardinalities of first-seam diagrams. A
telescoping identity removes those diagrams from the computation of
the active widths. Each is the real width less the Hamming weight
of the corresponding fixed-width bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
open Contents Young Young.Cut.Panel RectangleSchedule RectangleSchedule.Geometry
open Inbound Edge CliffordT

namespace Count
variable {a q c i j : ℕ} {g : Geometry} (x : g.OpenInput a q)

def hit (i : ℕ) := ∑ j ∈ Finset.range q, booked x.bits (i,j)

def level (i : ℕ) := (g.firstSeam a q x).bands.cut i

theorem current (i : ℕ) : level x i = (rowRuns x).cut i := by
  rw [level,Seam.band_cut,Seam.level,firstSeam,transport_shapes]
  rfl

theorem row_amount (s : g.Opposite a q) (hi : i < a) :
    level x (i+1) - level x i + hit x i = g.capacity (Edge.row i) := by
  obtain ⟨b,h⟩ := witness s x
  rw [current,current]
  exact MatchCircuit.full_row s x ⟨b,h⟩ hi

theorem span (s : g.Opposite a q) (lo : i ≤ j) (hi : j ≤ a) :
    (level x j - level x i) + ∑ k ∈ Finset.Ico i j, hit x k =
      rowRank g j - rowRank g i := by
  induction j,lo using Nat.le_induction with
  | base => simp
  | succ j ij ih =>
    rw [Finset.sum_Ico_succ_top ij,rowRank]
    have step := row_amount x s hi
    have le : level x i ≤ level x j := (g.firstSeam a q x).bands.mono ij (by omega)
    have top : level x j ≤ level x (j+1) := (g.firstSeam a q x).bands.mono (by omega) hi
    have := rowRank_mono g ij
    specialize ih (by omega)
    omega

def weight {n : ℕ} (u : Bits n) := ∑ k, (u k).toNat

theorem bank (i : ℕ) (len : j ≤ c) :
    weight (Pending.bank c q i j x.bits) = ∑ k ∈ Finset.Ico i (i+j), hit x k := by
  rw [weight,← Equiv.sum_comp finProdFinEquiv,Fintype.sum_prod_type,Finset.sum_comm]
  have e (t : Fin q) :
      (∑ k : Fin c, (Pending.bank c q i j x.bits (finProdFinEquiv (k,t))).toNat) =
        ∑ k ∈ Finset.Ico i (i+j), booked x.bits (k,t.val) := by
    simpa only [Pending.tally,Pending.column,List.map_ofFn,List.sum_ofFn] using
      Pending.column_tally x.bits i len t
  simp only [e]
  rw [Finset.sum_comm]
  exact Finset.sum_congr rfl fun k _ =>
    Fin.sum_univ_eq_sum_range (fun t => booked x.bits (k,t)) q

end Count

namespace Tie
open Count
variable {m c q : ℕ} (T : Tie m c q) (z : T.Start)

def reduced := Inbound.active z T.left T.plan

def original (b : Bool) :=
  let r := rowRank T.source.geom
  if b then r T.count - r T.plan.b else r T.plan.b - r 0

def lowBank := Pending.bank c q 0 T.plan.b z.bits
def highBank := Pending.bank c q T.plan.b (T.count - T.plan.b) z.bits

theorem low_width :
    (T.reduced z).x + weight (T.lowBank z) = T.original false := by
  change level z T.plan.b - level z T.plan.a + weight (Pending.bank c q 0 T.plan.b z.bits) =
    rowRank T.source.geom T.plan.b - rowRank T.source.geom 0
  rw [T.first,Count.bank _ _ T.low,Nat.zero_add]
  exact span z T.source.signs (Nat.zero_le _) (T.plan.bc.trans T.plan.fit)

theorem high_width :
    (T.reduced z).y + weight (T.highBank z) = T.original true := by
  change level z T.plan.c - level z T.plan.b +
    weight (Pending.bank c q T.plan.b (T.count-T.plan.b) z.bits) =
    rowRank T.source.geom T.count - rowRank T.source.geom T.plan.b
  have h := T.plan.bc.trans T.plan.fit
  rw [T.last,Count.bank _ _ T.high,Nat.add_sub_of_le h]
  exact span z T.source.signs h le_rfl

end Tie
end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Rect
