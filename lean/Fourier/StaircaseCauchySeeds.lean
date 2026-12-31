import Fourier.StaircaseCauchyAcceptance
import Fourier.StaircaseCauchyBatch

/-!
# Bit-level conditions before the launch

The descriptor and the source are already written, the partner is zero
and the enable bit equals the complement of the Boolean failure marker.
For the right launch the flag reads precisely the two partner fields.
For the left launch its enable is wired to a separate zero bit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect

variable {a : Plan} {n g h : ℕ} {X Y I Z : Type}
    [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]

abbrev Seeds (a : Plan) (I : Type) (n : ℕ) := Fin a.J × I → Bits n

structure Origin (a : Plan) (r : Route n a.d g) (D P : Dictionary h a.d) (side : Bool)
    (source : I ↪ Bits (a.d+1)) (b : Seeds a I n) : Prop where
  blank : ∀ i j, b i (r.partner j) = false
  slot : ∀ i, (r.command (b i)).slot = i.1.val
  label : ∀ i, (r.command (b i)).query = source i.2
  active : ∀ i, b i r.enabled = !(Lane.failure a r D P side (b i))

structure RightWires (a : Plan) (r : Route n a.d g) (s : Fmm.Offer.Selection n a.d g)
    (b : Seeds a I n) : Prop where
  addr : s.addr = r.addr
  row : s.row = r.partner
  col : s.col = r.source
  active : s.enabled = r.enabled
  blank : ∀ i, b i s.target = false

structure LeftWires (a : Plan) (r : Route n a.d g) (s : Fmm.Offer.Selection n a.d g)
    (b : Seeds a I n) : Prop where
  active : ∀ j, s.enabled ≠ r.partner j
  off : ∀ i, b i s.enabled = false

variable {r : Route n a.d g} {s : Fmm.Offer.Selection n a.d g}
    {D P : Dictionary h a.d} {source : I ↪ Bits (a.d+1)} {side : Bool}
    {b : Seeds a I n}

theorem Origin.key (o : Origin a r D P side source b) (target : Z ↪ Bits (a.d+1))
    (i : Fin a.J × I) (x : Bits n) (hx : erase r.partner x = b i) :
    (Lane.query a r target source).key x = some i := by
  have h := erase_command (a := a) r x
  rw [hx,o.slot,o.label] at h
  simp only [Lane.query,← h.1,← h.2]
  exact Lane.parse_hit _ _

theorem Origin.live [Fintype Z] {tree : Tree n (a.d+1) Z} (o : Origin a r D P side source b)
    (cert : Lane.Certified a r D P side tree) (i : Fin a.J × I) :
    b i r.enabled = true ↔ Fmm.Packet.mass (tree.weight (b i)) ≠ 0 := by
  rw [o.active,← tree.root,ne_eq,← cert.marker]
  simp

theorem LeftWires.disabled_at (o : LeftWires a r s b) (i : Fin a.J × I)
    (v : Bits (a.d+1)) :
    (s.fields (fill r.partner (b i) v)).enabled = false :=
  (fill_outside _ _ _ _ (fun ⟨j,e⟩ => o.active j e.symm)).trans (o.off i)

variable {S : Strict a X Y} {R C : Dictionary h a.d}
    {br : Seeds a (Option Y) n} {bl : Seeds a X n}

theorem row_agree (o : Origin a r R C true S.colLabel br) (p : Fin a.J × Option Y)
    (x : Bits n) (hx : erase r.partner x = br p) :
    (S.rowTree (rows S r)).weight x = S.geom.row p.1 p.2 := by
  have h : (rows S r).key x = some p := o.key _ p x hx
  simp only [Strict.rowTree,h]

theorem col_agree (o : Origin a r C R false S.rowLabel bl) (p : Fin a.J × X)
    (x : Bits n) (hx : erase r.partner x = bl p) :
    (S.colTree (cols S r)).weight x = S.geom.col p.1 p.2 := by
  have h : (cols S r).key x = some p := o.key _ p x hx
  simp only [Strict.colTree,h]

def partner (r : Route n a.d g) (x : Bits n) (v : Bits (a.d+1)) := fill r.partner x v

theorem right_fields (o : Origin a r R C true S.colLabel br) (w : RightWires a r s br)
    (p : Fin a.J × Option Y) (i : X) (active : br p r.enabled = true)
    (slot : S.geom.location i p.2 = p.1) :
    s.fields (partner r (br p) (S.rowLabel i)) = hit a S i p.2 ∧
      partner r (br p) (S.rowLabel i) s.target = false := by
  have row : partner r (br p) (S.rowLabel i) ∘ s.row = S.rowLabel i := by
    rw [w.row]
    exact funext fun j => fill_apply _ _ _ _
  have col : partner r (br p) (S.rowLabel i) ∘ s.col = S.colLabel p.2 := by
    rw [w.col,← o.label p]
    exact funext fun j => fill_outside _ _ _ _ (fun ⟨u,e⟩ => r.noSource j u e.symm)
  have addr : partner r (br p) (S.rowLabel i) ∘ s.addr = br p ∘ r.addr := by
    rw [w.addr]
    exact funext fun j => fill_outside _ _ _ _ (fun ⟨u,e⟩ => r.noAddr j u e.symm)
  have enabled : partner r (br p) (S.rowLabel i) s.enabled = true := by
    rw [w.active]
    exact (fill_outside _ _ _ _ (fun ⟨u,e⟩ => r.noEnable u e.symm)).trans active
  have number : Boolean.Compare.value (br p ∘ r.addr) = Tag.number (S.geom.common i p.2) :=
    (o.slot p).trans (congrArg Fin.val slot.symm)
  refine ⟨?_,?_⟩
  · rw [Fmm.Offer.Selection.fields,row,col,addr,number,enabled]; rfl
  · refine (fill_outside _ _ _ _ ?_).trans (w.blank p)
    rintro ⟨u,e⟩
    exact s.noRow u (by rw [w.row]; exact e)

end Fourier.Staircase.Cauchy
