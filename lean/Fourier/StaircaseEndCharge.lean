import Fourier.StaircaseEndLabels
import Fourier.StaircaseMeetingInstall

/-!
# The compact edge charges from one public coordinate array

The compression reads exactly the wires used by the two strip passes.
The pending bits are copied, and the initial cached vertex is supplied
by the exterior left boundary.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Reserve
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open Sweep Sweep.Mobile Sweep.Mobile.MeetingEdge Strip CliffordT Finset

variable {b N p t n m r q : ℕ} {g h : Geometry} {f : Frontier} {cs : List Cell}
    (av : Ready r q f cs) (size : g.rank q ≤ b)
    (room : Store.count h f ≤ 2*b) (le : g.capacity ≤ h.capacity)

include av size le in
theorem recovered (x : g.Cut f cs) (i : Fin f.length) :
    LocalRows.recover room i (code h b x) = Store.change x i.val := by
  have eq (j) : LocalRows.boxes room i (code h b x) j = Store.position (Store.change x i.val) j.val :=
    read av size room x i j
  ext c
  rw [LocalRows.recover,LocalRows.unpad,mem_image,Store.listed _ ((Store.change_cap x i).trans (le _))]
  constructor
  · rintro ⟨j,hj,rfl⟩
    have e := (mem_filter.mp hj).2
    rw [eq] at e
    refine ⟨j,?_⟩
    rw [eq]
    rw [Store.position] at e ⊢
    split at e
    · next lt => rw [dif_pos lt];rfl
    · exact False.elim (Nat.not_lt_zero _ e)
  · rintro ⟨j,hj⟩
    exact ⟨j,mem_filter.mpr ⟨mem_univ _,by rw [eq,hj];simp⟩,by rw [eq,hj];simp⟩

def recoverAt (tag : Bits (storeSize b)) (e : RectangleSchedule.Edge) :=
  if he : e ∈ f then LocalRows.recover room ⟨f.idxOf e,List.idxOf_lt_length_iff.mpr he⟩ tag else ∅

def pending (tag : Bits (storeSize b)) : Bits (bitReserve b) := tag ∘ Fin.castAdd _

variable (R : Shelf (allocation N p t b) b r q)

def pack (tag : Bits (storeSize b)) : Bits R.width :=
  R.pack (pending tag) (fun e =>
    packet (allocation N p t b) (R.full e) b (h.sign e) (recoverAt room tag e))

include av size le in
theorem compressed (sgn : g.sign = h.sign) (x : g.Cut f cs) :
    pack room R (code h b x) = R.record x := by
  have left : pending (code h b x) = Store.pending (bitReserve b) x.bits :=
    funext fun i => Fin.append_left _ _ _
  rw [pack,left,Shelf.record]
  funext j
  cases j using Fin.addCases with
  | left j => simp only [Shelf.pack,Fin.append_left]
  | right j =>
    let i := ((finSigmaFinEquiv (n := fun i => R.bits ((initial r q).get i))).symm j).1
    have mem : (initial r q).get i ∈ f := by
      obtain ⟨_,_,route⟩ := av
      exact route.perm.mem_iff.mp (List.get_mem _ _)
    have e := recovered av size room le x ⟨f.idxOf ((initial r q).get i),List.idxOf_lt_length_iff.mpr mem⟩
    simp only [Shelf.pack,Fin.append_right,Function.comp_apply]
    rw [Shelf.blocks,sgn]
    have value : recoverAt room (code h b x) ((initial r q).get i) =
        Store.change x (f.idxOf ((initial r q).get i)) := by rw [recoverAt,dif_pos mem,e]
    erw [value]

variable (fit : Port.HandOff.count (allocation N p t b) ≤ m) (T : Port.Lists.Format N p t b)

def cache (L : YoungDiagram) (tag : Bits (storeSize b)) : Bits (m+R.width) :=
  Fin.append (resident fit (image T L)) (pack room R tag)

include av size le in
theorem cache_at (sgn : g.sign = h.sign) (x : g.Cut f cs) :
    cache room R fit T g.left (code h b x) = R.atVertex fit T 0 x := by
  rw [cache,compressed av size room le R sgn,Shelf.atVertex,x.start]

end Fourier.Staircase.Profile.EdgeScan.Reserve
