import Fourier.StaircaseStripColumn

/-!
# Coherent sampling of the next endpoint

One public circuit works for every supported strip. The dictionary always
has the same size. Its artificial pole occupies slot zero, with two more
slots reserved for each allocated line, even after the line is exhausted.
The mathematical chart reads only the retained register.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Digit CliffordT.Synthesis FiniteExterior Fmm Fmm.Shared Fmm.Integer

structure Stock (a : Plan) (r : ℕ) where
  lines : Lines r
  fits : lines.Fits a
  spare : r < a.K

namespace Stock

variable {a : Plan} {r : ℕ} (D : Stock a r)

theorem room : Fintype.card D.lines.Active < a.K :=
  D.lines.active_count.trans_lt D.spare

def index : Option D.lines.Active ⊕ D.lines.Active → ℕ
  | .inl none => 0
  | .inl (some i) => 2*i.val.val+2
  | .inr i => 2*i.val.val+1

def slots : Option D.lines.Active ⊕ D.lines.Active ↪ Fin (2^height (plan a)) where
  toFun t := ⟨D.index t,by
    apply lt_of_lt_of_le _ (capacity (plan a)).1
    have : r < (plan a).K := D.spare
    rcases t with (_|i)|i <;> simp only [index] <;> omega⟩
  inj' := by
    rintro ((_ | i) | i) ((_ | j) | j) h <;>
      have eq := congrArg Fin.val h <;> simp only [index] at eq
    all_goals first | rfl | omega | (congr 2; apply Subtype.ext; apply Fin.ext; omega)

def raw := Raw.input (enlarged (D.lines.square a D.fits) D.room) D.slots

def ready : Bits (Physical.wires (plan a)) :=
  MassCircuit.ready (Physical.src (plan a)) (height (plan a)) D.raw

def start : Bits (Physical.wires (plan a)) := Physical.state (plan a) D.raw (fun _ _ => false)

end Stock

namespace Sample

variable {a : Plan} {b r : ℕ}

def size (a : Plan) := Lookup.size (plan a) (height (plan a))
def work (a : Plan) := Tree.Lookup.work (plan a) (size a)
def chip (a : Plan) (b : ℕ) := b+(plan a).d+work a+1

def front (d : ℕ) (e : Fin (Physical.wires (plan a)) ↪ Fin b) :
    Fin (Physical.wires (plan a)) ↪ Fin (b+d) :=
  ⟨fun j => (e j).castAdd d,fun _ _ eq => e.injective (Fin.ext (congrArg (Fin.val (n := b+d)) eq))⟩

variable (e : Fin (Physical.wires (plan a)) ↪ Fin b)
  (site : Bits b → Option (Stock a r))

def query : Tree.Lookup (plan a) (b+(plan a).d) (plan a).d (size a) :=
  Lookup.lookup (MassCircuit.fields (Physical.src (plan a)) (height (plan a))
    (front (a := a) (plan a).d e)) (Column.line b _)

def view (D : Stock a r) :=
  table (D.lines.square a D.fits) D.room (Column.line b (plan a).d)

def chart : (query (a := a) e).Calibration :=
  (query (a := a) e).chart (view (a := a) (b := b) (r := r)) (fun x => site (Column.headWord x))

variable (D : Stock a r) (p : Bits b) (name : site p = some D) (loaded : p ∘ e = D.ready)

include name loaded in
theorem exact {x : Bits (b+(plan a).d)} (h : Column.headWord x = p) (i : Fin (plan a).d) :
    (chart e site).angle i x = (tree (D.lines.square a D.fits) (Column.line b _)).theta i x := by
  have data : x ∘ front (a := a) (plan a).d e = D.ready := by
    change Column.headWord x ∘ e = _
    rw [h,loaded]
  have valid : (query (a := a) e).ValidAt (view (b := b) D) x :=
    Lookup.installed _ D.slots data
  unfold view at valid
  simp [chart,Tree.Lookup.chart,h,name,valid,view]

include name loaded in
theorem sample {k : ℕ} {w : Fin (k+1) → ℕ} (z : D.lines.Lists w) (K : Routine) (o : ℕ) :
    (chart e site).reference (Column.line b _) (ket _ (Fin.append p (fun _ => false)) false) =
    ∑ i : D.lines.Active, ((Real.sqrt (mass (Lines.labels o w) (z.rank i)) /
      Real.sqrt ((k:ℝ)+1) : ℝ) : ℂ) •
      ket (work a) (Fin.append p (address (D.lines.square a D.fits) i)) false := by
  have hn : ∀ x, Packet.mass ((tree (D.lines.square a D.fits) (Column.line b _)).weight x) ≠ 0 :=
    fun x => by rw [Lines.normalization _ D.fits z]; positivity
  rw [Column.column (chart e site) _ p rfl hn (fun _ => exact e site D p name loaded)
    K (D.lines.square a D.fits).a (fun _ => rfl)]
  apply Finset.sum_congr rfl
  intro i _
  have h := Lines.entry (Column.line b _) D.fits z o (fun _ => false) i
  exact congrArg (fun t : ℝ => (t:ℂ) • ket (work a)
    (Fin.append p (address (D.lines.square a D.fits) i)) false) h

end Sample
end Fourier.Staircase.Peel
