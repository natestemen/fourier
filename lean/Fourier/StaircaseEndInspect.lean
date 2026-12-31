import Fourier.StaircaseEndLookup
import Fourier.StaircaseEndCharge

/-!
# Recovering a coordinate from two consecutive cache images

Only the first run bank at each endpoint is read. The proof applies
to every placement, including the first and last edges of the cut.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Profile.EdgeScan.Lookup
open RectangleSchedule RectangleSchedule.Geometry Sweep Sweep.Mobile.MeetingEdge
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move CliffordT

variable {a : FiniteExterior.Plan} {b N p t m r q : ℕ} {f : Frontier}
    {cs : List Cell} {g : Geometry} {D : YoungDiagram} {L : ListAt a}

def column (a : FiniteExterior.Plan) (x : Bits (one a)) (i : Fin (a.K-1)) (w : Bool) :=
  Boolean.Compare.value (fun j => x (Fin.natAdd a.d (fields a (i,w,j))))

def parse (a : FiniteExterior.Plan) (x : Bits (one a)) : ListAt a :=
  fun i => ⟨column a x i false,column a x i true⟩

theorem parse_at (ok : Describes a D L) (fit : D.card < 2^a.d) :
    parse a (code a D L) = L := by
  funext i
  have value (w : Bool) : column a (code a D L) i w = number (L i) w := by
    have small : number (L i) w < 2^a.d := by
      cases w
      · exact (ok.small i).1.trans_lt fit
      · exact (ok.small i).2.trans_lt fit
    have eq : (fun j => code a D L (Fin.natAdd a.d (fields a (i,w,j)))) =
        Digit.binary a.d (number (L i) w) := by
      funext j
      simp only [code,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply]
    rw [column,eq,Digit.binary_value _ _ small]
  rw [parse,value,value]
  rfl

def extract (fit : Port.HandOff.count a ≤ m) (w : Bits m) : Bits (one a) :=
  fun i => w (Source.wires fit (((i.castAdd (one (patch a))).castAdd
    (one a+one (patch a))).castAdd (Cauchy.Cuts.Runs.Move.space a)))

theorem extract_at (fit : Port.HandOff.count a ≤ m) (x : Bits (one a)) :
    extract fit (resident fit x) = x := by
  funext i
  simp only [extract,resident,Source.pad_wire,cold,Port.HandOff.pair,Fin.append_left]

variable {R : Shelf (allocation N p t b) b r q} (T : Port.Lists.Format N p t b)
    (fit : Port.HandOff.count (allocation N p t b) ≤ m)
    (small : b ≤ 2*N) (av : Ready r q f cs) (limit : g.rank q ≤ b)

def peek (R : Shelf (allocation N p t b) b r q) (x : Bits (m+R.width)) :=
  parse (allocation N p t b) (extract fit (x ∘ Fin.castAdd R.width))

include small av limit in
theorem peek_at (i : ℕ) (x : g.Cut f cs) :
    peek fit R (R.atVertex fit T i x) = T.rows (x.shape i) := by
  have c := (x.rank_bound av i).trans limit
  have e : R.atVertex fit T i x ∘ Fin.castAdd R.width =
      resident fit (image T (x.shape i)) := funext fun _ => Fin.append_left _ _ _
  rw [peek,e,extract_at]
  exact parse_at (T.reads _ c) (Port.Lists.range small p t c)

def adjacent (e : RectangleSchedule.Edge) (L U : ListAt a) (b j : ℕ) : Cell :=
  match e with
  | .row _ => slot U L b j
  | .col _ => slot L U b j

include small av limit in
theorem adjacent_at (R : Shelf (allocation N p t b) b r q) (x : g.Cut f cs)
    (i : Fin f.length) (j : ℕ) :
    adjacent (f.get i) (peek fit R (R.atVertex fit T i.val x))
      (peek fit R (R.atVertex fit T (i.val+1) x)) b j =
      Store.position (Store.change x i.val) j := by
  rw [peek_at T fit small av limit,peek_at T fit small av limit]
  have h := x.link i.val (f.get i) (List.getElem?_eq_getElem i.isLt)
  have l := (x.rank_bound av i.val).trans limit
  have u := (x.rank_bound av (i.val+1)).trans limit
  have bits : b < 2^(allocation N p t b).d :=
    lt_of_le_of_lt (by omega : b ≤ 3*b) (DiagramWindow.grid_range (p := p) (r := t) small)
  unfold Store.change
  generalize f.get i = e at h ⊢
  cases e with
  | row _ =>
    rw [symmDiff_comm,symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr h.1.le)]
    exact slot_at h.1.le (T.reads _ u) (T.reads _ l) l bits j
  | col _ =>
    rw [symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr h.1.le)]
    exact slot_at h.1.le (T.reads _ l) (T.reads _ u) u bits j

end Fourier.Staircase.Profile.EdgeScan.Lookup
