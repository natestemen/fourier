import Fourier.StaircaseEndTrays

/-!
# A public edge reservation independent of the exterior label

The placement of a private cut depends on its capacities. For the two
strip passes use a second encoding of exactly the same width. Every
edge has its full reservation, including the missing slots. The pending
bit table is unchanged.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Strip CliffordT

variable {n b r q : ℕ} {s : Orientation} {g h : Geometry} {a : Frontier} {cs : List Cell}

def layout (W : Tile n) (A : W.Shapes) (d : Orientation) : Geometry where
  left := ⊥
  right := ⊥
  capacity
    | .row i => W.reserved A d false i
    | .col i => W.reserved A d true i
  sign
    | .row _ => sign d false
    | .col _ => sign d true

variable (W : Tile n) (Y : W.place.Exit s) (A : W.Shapes) (d : Orientation)

theorem degree : (W.bundle Y A d).capacity ≤ (layout W A d).capacity := by
  rintro (_|_) <;> exact W.degree_bound Y A d _ _

theorem count (fit : n ≤ b)
    (ready : Ready (W.runs A d false) (W.runs A d true) a cs) :
    Store.count (layout W A d) a ≤ 2*b := by
  obtain ⟨_,_,route⟩ := ready
  have length (c : Bool) :
      ((List.range (W.runs A d c)).map (W.reserved A d c)).sum ≤ b := by
    rw [← List.sum_toFinset _ List.nodup_range,List.toFinset_range,volume]
    exact (Nat.le_add_left _ _).trans ((W.side c).fit.trans fit)
  rw [Store.count_sum,← (route.perm.map (layout W A d).capacity).sum_eq,initial,List.map_append,
    List.sum_append,RectangleSchedule.rows,cols,List.map_reverse,List.sum_reverse,List.map_map,
    List.map_map,two_mul]
  exact Nat.add_le_add (length false) (length true)

def boxes (h : Geometry) (x : g.Cut a cs) (i : Fin (Store.count h a)) :=
  let j : Store.Address h a := finSigmaFinEquiv.symm i
  Store.position (Store.change x j.1.val) j.2.val

def code (h : Geometry) (b : ℕ) (x : g.Cut a cs) : Bits (storeSize b) :=
  Fin.append (Store.pending (bitReserve b) x.bits) (Binary.array b (2*b) (boxes h x))

theorem original (x : g.Cut a cs) : code g b x = Store.code b (bitReserve b) x := rfl

variable (ready : Ready r q a cs) (fit : g.rank q ≤ b)
    (room : Store.count h a ≤ 2*b) (x : g.Cut a cs) (i : Fin a.length)

include ready fit in
theorem read (j : Fin (h.capacity (a.get i))) :
    LocalRows.coordinates b (code h b x ∘ LocalRows.wires room i j) =
      Store.position (Store.change x i.val) j.val := by
  refine Eq.trans (congrArg (LocalRows.coordinates b) ?_)
    (LocalRows.decode _ (Store.change_fit ready fit x i.val j.val))
  funext u
  have ok : (Factor.Sensor.slot room i j).val < Store.count h a :=
    (finSigmaFinEquiv (n := fun k => h.capacity (a.get k)) ⟨i,j⟩).isLt
  erw [Function.comp_apply,LocalRows.wires,code,Fin.append_right,Binary.array,Binary.field_at,
    dif_pos ok]
  have name : boxes h x (finSigmaFinEquiv (n := fun l => h.capacity (a.get l)) ⟨i,j⟩) =
      Store.position (Store.change x i.val) j.val := by
    unfold boxes
    rw [Equiv.symm_apply_apply]
  simp only [Factor.Sensor.slot,Fin.val_castLE,Fin.eta,name]

def edge (room : Store.count h a ≤ 2*b) (i : Fin a.length) : Edge b (storeSize b) :=
  ⟨h.capacity (a.get i), h.sign (a.get i),LocalRows.wires room i⟩

def extend (e : Edge b (storeSize b)) : Edge b (tagWidth b) :=
  ⟨e.length,e.sign,fun j => Fin.castAdd _ ∘ e.loc j⟩

include ready fit in
theorem reads (le : g.capacity ≤ h.capacity) :
    (edge room i).Reads (code h b x) (h.sign (a.get i)) (Store.change x i.val) :=
  ⟨rfl,(Store.change_cap x i).trans (le _),read ready fit room x i⟩

include ready fit in
theorem marked (le : g.capacity ≤ h.capacity) (mask : Bits (b*sizeBits b)) :
    (extend (edge room i)).Reads (Fin.append (code h b x) mask)
      (h.sign (a.get i)) (Store.change x i.val) := by
  refine ⟨rfl,(Store.change_cap x i).trans (le _),?_⟩
  intro j
  refine Eq.trans (congrArg (LocalRows.coordinates b) ?_) (read ready fit room x i j)
  funext u
  exact Fin.append_left _ _ _

end Fourier.Staircase.Profile.EdgeScan.Reserve
