import Fourier.StaircaseMeetingNames
import Fourier.StaircaseMeetingTransfer

/-!
# Reading a diagram from a cache and a neighbor from a packet

A signed change determines either endpoint from the other. This
follows from the two-sided action of the hand-off circuit, including
the erasure of the old cache. It does not require injectivity of the
map sending an unbased strip to its row increments.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT Exterior.Batch Port Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move
open Young.StripSeed Strip RectangleSchedule RectangleSchedule.Geometry DiagramWindow

variable {a : FiniteExterior.Plan} {D E : YoungDiagram} {A B : ListAt a}
    {h q r b N p t : ℕ}

theorem code_unique (x : Describes a D A) (y : Describes a E B)
    (sx : D.card < 2^a.d) (sy : E.card < 2^a.d) (eq : code a D A = code a E B) : D = E := by
  have f (k : Fin (a.K-1)) (w : Bool) : number (A k) w = number (B k) w := by
    have g : Digit.binary a.d (number (A k) w) = Digit.binary a.d (number (B k) w) := by
      funext i
      simpa only [Cauchy.Cuts.Runs.code,Fin.append_right,Function.comp_apply,Equiv.symm_apply_apply] using
        congrFun eq (Fin.natAdd a.d (fields a (k,w,i)))
    have l : number (A k) w < 2^a.d := by rw [number];split <;> have := x.small k <;> omega
    have u : number (B k) w < 2^a.d := by rw [number];split <;> have := y.small k <;> omega
    exact (Digit.binary_value _ _ l).symm.trans ((congrArg Boolean.Compare.value g).trans
      (Digit.binary_value _ _ u))
  have H (k) : (A k).height = (B k).height := f k false
  have W (k) : (A k).width = (B k).width := f k true
  apply YoungDiagram.ext
  ext ⟨j,k⟩
  simp only [YoungDiagram.mem_cells,YoungDiagram.mem_iff_lt_rowLen,x.rows,y.rows,H,W]

variable (T : Lists.Format N p t b) (small : b ≤ 2*N)

def image (X : YoungDiagram) := code (allocation N p t b) X (T.rows X)

include small in
theorem image_unique (dx : D.card ≤ b) (ex : E.card ≤ b) (eq : image T D = image T E) :
    D = E :=
  code_unique (T.reads D dx) (T.reads E ex) (Lists.range small p t dx)
    (Lists.range small p t ex) eq

theorem state_unique (fit : HandOff.count a ≤ q) (side : Bits r)
    (x y : Bits (one a)) (eq : state fit x side = state fit y side) : x = y := by
  have raw := (EuclideanSpace.basisFun (Bits (q+r)) ℂ).toBasis.injective eq
  have banks := (RectangleSchedule.UnitGrid.Chunks.Binary.pieces raw).1
  have e := Source.pad_inj fit banks
  unfold cold HandOff.pair at e
  have f := (RectangleSchedule.UnitGrid.Chunks.Binary.pieces e).1
  exact (RectangleSchedule.UnitGrid.Chunks.Binary.pieces
    (RectangleSchedule.UnitGrid.Chunks.Binary.pieces f).1).1

variable (normal : Lists.Canonical T) (fit : HandOff.count (allocation N p t b) ≤ q)
    (slot : Fin (length (allocation N p t b) h) → Fin r)

include normal small in
theorem step {s : Orientation} (v : Valid s D E) (cap : E.card ≤ b) (le : E.card-D.card ≤ h)
    (side : Bits r) (e : side ∘ slot =
      packet (allocation N p t b) h b s (E.cells \ D.cells)) :
    eval (climb (Sweep.depth N p t b) fit slot) (state fit (image T D) side) =
      state fit (image T E) side := by
  have dc := (size_le v.le).trans cap
  exact climb_at (a := allocation N p t b) (b := b) (h := h) (Sweep.depth N p t b) fit slot
    (normal D dc) (normal E cap) v cap (Nat.sqrt_le_sqrt (Nat.mul_le_mul_left 2 cap))
    (lt_of_le_of_lt (by omega : b ≤ 3*b) (grid_range (p := p) (r := t) small)) le side e

def directed (edge : Edge) :=
  match edge with
  | .row _ => reverse (climb (Sweep.depth N p t b) fit slot)
  | .col _ => climb (Sweep.depth N p t b) fit slot

include small normal in
theorem next {g : Geometry} {edge : Edge} {cs : List Cell} {z : BitTable cs}
    (link : g.Link z edge D E) (l : D.card ≤ b) (u : E.card ≤ b) (le : g.capacity edge ≤ h)
    (side : Bits r) (e : side ∘ slot =
      packet (allocation N p t b) h b (g.sign edge) (D.cells ∆ E.cells)) :
    eval (directed fit slot edge) (state fit (image T D) side) = state fit (image T E) side := by
  cases edge with
  | row i =>
    obtain ⟨v,len⟩ := link
    rw [symmDiff_comm,symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr v.le)] at e
    rw [directed,eval_reverse]
    exact (eval _).symm_apply_eq.mpr (step T small normal fit slot v l (by omega) side e).symm
  | col i =>
    obtain ⟨v,len⟩ := link
    rw [symmDiff_of_le (YoungDiagram.cells_subset_iff.mpr v.le)] at e
    rw [directed]
    exact step T small normal fit slot v u (by omega) side e

theorem directed_cost (edge : Edge) :
    (directed fit slot edge).length ≤
      44000*(allocation N p t b).K*(allocation N p t b).D^3 := by
  cases edge
  · rw [directed,reverse_length]; exact gates (Sweep.depth N p t b) fit slot
  · rw [directed]; exact gates (Sweep.depth N p t b) fit slot

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
