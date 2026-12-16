import Fourier.OpenLaneBijection

/-!
# Entries of the two old-position arrays

The input arrays consist of ordinary inverse permutation entries
offset by the physical beginning of their run. No traversal or
inversion of the chronological mask occurs in their definition.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

def address (S : Series (m+k) q) (e : S.cut 0 = m) (u : Fin k) :
    (j : Fin q) × Fin (S.amount j.val) :=
  let h := S.locate ((Young.Cut.tailBand m k).slot u)
    (e.symm ▸ (show m ≤ m + u.val from Nat.le_add_right _ _))
  ⟨h.choose,h.choose_spec.choose⟩

theorem address_eq (S : Series (m+k) q) (e : S.cut 0 = m) (u : Fin k) :
    (S.interval (address S e u).1).slot (address S e u).2 = (Young.Cut.tailBand m k).slot u :=
  (S.locate ((Young.Cut.tailBand m k).slot u) (by rw [e];exact Young.Cut.tail_late _)).choose_spec.choose_spec

def rowLocations (p : Full g r q) (u : Fin (rowCount x)) : ℕ :=
  let a := address (rowRuns x) rfl u
  rowRank g a.1.val + image (p.1 a.1)⁻¹ a.2.val - g.right.card

def colLocations (p : Full g r q) (u : Fin (left x 0)) : ℕ :=
  let a := address (runs x) rfl u
  g.rank a.1.val + image (p.2 a.1)⁻¹ a.2.val - g.left.card

theorem addressed (p : (rowColors x).Names) (u : Fin (rowCount x)) :
    let a := address (rowRuns x) rfl u
    (chain x 0).card + ((rowName x p)⁻¹ u).val =
      (inputRows x a.1.val).card + image (p a.1)⁻¹ a.2.val := by
  intro a
  let T := Young.Cut.tailBand (chain x 0).card (rowCount x)
  let A := rowColors x
  have old : (A.band a.1).slot a.2 = T.slot u := address_eq (rowRuns x) rfl u
  rw [show image (p a.1)⁻¹ a.2.val = ((p a.1)⁻¹ a.2).val from image_at _ a.2]
  change (T.slot ((rowName x p)⁻¹ u)).val = ((A.band a.1).slot ((p a.1)⁻¹ a.2)).val
  apply congrArg Fin.val
  apply (A.relabel p).injective
  rw [Colors.on_band,show p a.1 ((p a.1)⁻¹ a.2) = a.2 from (p a.1).apply_symm_apply _,old]
  change (rowColors x).relabel p _ = _
  rw [← rowName_eq x p,show T.embed (rowName x p) (T.slot ((rowName x p)⁻¹ u)) =
    T.slot (rowName x p ((rowName x p)⁻¹ u)) from
      Equiv.Perm.extendDomain_apply_image _ (Equiv.ofInjective T.slot T.inj) _]
  simp

theorem Explains.row {u : A s x} {p : Full g r q} (h : Explains s x u p) :
    rowPositions s x u.1 u.2 = rowLocations x p := by
  funext i
  let a := address (rowRuns x) rfl i
  change wire u.1.val ((chain x 0).card + ((rowName x u.2)⁻¹ i).val) - g.right.card = _
  rw [addressed]
  exact congrArg (· - g.right.card) (h.earlier a.1 _ a.2.isLt)

theorem Explains.col {u : A s x} {p : Full g r q} (h : Explains s x u p) :
    oldSlot s x u.1 = colLocations x p := by
  funext i
  let a := address (runs x) rfl i
  have e : (chain x a.1.val).card + a.2.val = (chain x 0).card + i.val :=
    congrArg Fin.val (address_eq (runs x) rfl i)
  have z := h.fresh a.1 a.2.val a.2.isLt
  rw [e] at z
  change preimage u.1.val ((chain x 0).card + i.val) - g.left.card = _
  rw [← z,preimage_wire];rfl

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
