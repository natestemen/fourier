import Fourier.OpenMultiplicity

/-!
# The actual local encoder as two skew lookups and one matching amplitude

At a thin input both skew tableau indices and the matching assignment
are deterministic. The grouped coefficient at those three indices is
the whole answer, with the old multiplicity normalization. No sum over
orders, old words, or relative permutations remains in the interface.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Strip Edge
variable {r q : ℕ} {g : Geometry}

namespace Packet
variable {L R K L' R' : YoungDiagram} {d d' : ℕ}

def liftMask (hl : L = L') (hd : d = d') (b : Full L d) : Full L' d' := by
  subst L' d';exact b

theorem Point.transport {u : Packet L R K d} {P : Fill L} {S : Fill R} {b : Full L d}
    {V : Fill K} (p : u.Point V P S b) (hl : L = L') (hr : R = R') (hd : d = d') :
    (u.transport hl hr hd).Point V (hl ▸ P) (hr ▸ S) (liftMask hl hd b) := by
  subst L' R' d'
  exact p

end Packet

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q)

def normalizedMatching (b : g.Pending q 0) : ℂ := (multiplicity x : ℂ) * assignment s x b

/-- The coefficient at given old row, old column, and matching labels.
The valley test is a diagram comparison, irrespective of its size. -/
def lookup (K : YoungDiagram) (P : Fill g.left) (S : Fill g.right) (b : g.Pending q 0) : ℂ :=
  if K = chain x 0 then
    let Q := Packet.reference (chain x 0)
    rowState x Q P * columnState x Q S * normalizedMatching s x b
  else 0

theorem factors_lookup {K : YoungDiagram} {u : Packet g.left g.right K (g.rest q 0)}
    {d : Orientation} (uniform : ∀ i < q, g.sign (col i) = d)
    (dense : u.Dense) {P : Fill g.left} {S : Fill g.right} {b : g.Pending q 0}
    (p : u.Point (Packet.reference K) P S b) :
    u.factors (data s x) d = lookup s x K P S b := by
  by_cases h : K = chain x 0
  · subst K
    rw [← Packet.compare_factors _ _ _ dense (data_signed s x d uniform),
      Packet.compare,dif_pos rfl,lookup,if_pos rfl]
    refine (collapsed s x d uniform dense _ p).trans ?_
    dsimp only
    rw [rowState_eq]
    rfl
  rw [Packet.factors,dif_neg (Ne.symm h),lookup,if_neg h]

end Inbound
end Fourier.RectangleSchedule.Geometry

namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Geometry Geometry.Inbound Strip Edge
variable {g h : Geometry} {r q r' q' : ℕ}
  (s : g.Opposite r q) (t : h.Opposite r' q') (hl : g.left = h.left)
  (hr : g.right = h.right) (top : h.rank q' = g.rank q) (d : Orientation)

theorem byShuffles_lookup (thin : ∀ e, g.capacity e ≤ 1)
    (uniform : ∀ i < q', h.sign (col i) = d) (x : g.OpenInput r q) (y : h.OpenInput r' q') :
    byShuffles s t hl hr top d x y = conj (lookup t y (chain x 0)
      (hl ▸ rowIndex x thin) (hr ▸ colIndex x thin)
      (Packet.liftMask hl (rest_eq (baseEq hl) top) (ticket s x))) := by
  exact congrArg (conj : ℂ → ℂ)
    (factors_lookup t y uniform ((dense s x (fun _ _ => thin _)).transport hl hr _)
      ((Inbound.literal s x thin (Packet.reference _)).transport _ _ _))

end Fourier.RectangleSchedule.UnitGrid.Slice


namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (x : (W.place.active Y).OpenInput W.rowsN W.colsN)
    (y : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true))

include hc in
def matchIndex :=
  Packet.liftMask (L := (W.place.active Y).left) (L' := (W.contracted Y zR zC).left) rfl
    (Slice.rest_eq (g := W.place.active Y) (h := W.contracted Y zR zC) rfl (W.contracted_top Y zR zC sch hc)) (ticket (W.place.signs Y) x)

include hc in
def coefficient :=
  lookup (W.contracted_signs Y zR zC) y (chain x 0) (rowIndex (g := W.place.active Y) x (W.thin Y))
    (colIndex (g := W.place.active Y) x (W.thin Y)) (W.matchIndex Y sch zR zC hc x)

include hc in
theorem local_lookup (f : (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ) :
    W.localCompress Y sch zR zC hc f y =
      ∑ u, f u * conj (W.coefficient Y sch zR zC hc u y) := by
  apply Finset.sum_congr rfl
  intro u _
  exact congrArg (f u * ·) (Slice.byShuffles_lookup (W.place.signs Y)
    (W.contracted_signs Y zR zC) rfl rfl (W.contracted_top Y zR zC sch hc)
    (W.orient true) (W.thin Y) (fun _ _ => rfl) u y)

include hc in
theorem basis_lookup :
    W.localCompress Y sch zR zC hc (Pi.single x 1) y =
      conj (W.coefficient Y sch zR zC hc x y) := by
  rw [local_lookup W Y sch zR zC hc]
  simp [Pi.single_apply]

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
