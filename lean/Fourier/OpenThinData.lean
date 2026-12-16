import Fourier.OpenThinMask

/-!
# Reading the incoming word and the matching mask

Each thin input selects just one row word, one column word, and one
assignment. Evaluating the separated coefficient requires only those
two old skew amplitudes and the matching shuffle at this assignment.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Strip
variable {r q : ℕ} {g : Geometry}

namespace Packet
variable {L R K D : YoungDiagram} {d : ℕ}
  (u w : Packet L R K d) (s : Orientation) (Q : Fill K)

structure Point (u : Packet L R K d) (Q : Fill K)
    (P : Fill L) (S : Fill R) (b : Full L d) : Prop where
  rows : u.rows Q = Pi.single P 1
  cols : u.col Q = Pi.single S 1
  hits : u.assign = Pi.single b 1

def matched (b : Full L d) := ∑ c, u.assign c * phaseAt K R s b c

theorem at_point {P : Fill L} {S : Fill R} {b : Full L d}
    (p : u.Point Q P S b) :
    u.separated w s Q = w.rows Q P * w.col Q S * w.matched s b := by
  simp [separated,rowProduct,columnProduct,matching,matched,p.rows,p.cols,p.hits,
    Pi.single_apply,apply_ite (conj : ℂ → ℂ),ite_mul]

def select (v : Packet L R D d) (P : Fill L) (S : Fill R) (b : Full L d) (s : Orientation) :=
  if e : D = K then
    let t : Packet L R K d := e ▸ v
    t.rows (reference K) P * t.col (reference K) S * t.matched s b
  else 0

theorem factors_at (v : Packet L R D d) {P : Fill L} {S : Fill R} {b : Full L d}
    (p : u.Point (reference K) P S b) :
    u.factors v s = select (K := K) v P S b s := by
  unfold factors select
  split
  · exact at_point _ _ _ _ p
  · rfl

end Packet

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q) (thin : ∀ e, g.capacity e ≤ 1)

theorem literal (Q : Fill (chain x 0)) :
    (data s x).Point Q (rowWord x thin Q) (colWord x thin Q) (ticket s x) :=
  ⟨rows_delta x thin Q s,cols_delta x thin Q s,assignment_delta s x thin⟩

/-- The input word and assignment for the canonical choice of prefix.
Changing this choice in both old chains leaves the product unchanged. -/
def rowIndex := rowWord x thin (Packet.reference _)
def colIndex := colWord x thin (Packet.reference _)

theorem direct_point {D : YoungDiagram} (w : Packet g.left g.right D (g.rest q 0))
    (d : Orientation) :
    (data s x).factors w d =
      Packet.select (K := chain x 0) w (rowIndex x thin) (colIndex x thin) (ticket s x) d :=
  Packet.factors_at _ _ _ (literal s x thin _)

end Inbound
end Fourier.RectangleSchedule.Geometry
