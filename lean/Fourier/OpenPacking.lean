import Fourier.OpenCoordinates

/-!
# Explicit open-register packing in both directions

The same triple of two physical words and a mask decodes either
subdivision by the same prefix-count rules. The data of the fine and
coarse inputs are given by closed expressions. Existence and strip
legality follow from the checked support equivalence.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Packet
variable {L L' : YoungDiagram} {d d' : ℕ}

theorem lift_back (hl : L = L') (hd : d = d') (b : Full L d) :
    liftMask hl.symm hd.symm (liftMask hl hd b) = b := by subst L' d';rfl

end Fourier.RectangleSchedule.Geometry.Packet

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (a : W.PreparedInput Y zR zC)

include hc in
def fineMask : (W.place.active Y).Pending W.colsN 0 :=
  Packet.liftMask (L := (W.contracted Y zR zC).left) (L' := (W.place.active Y).left) rfl
    (Slice.rest_eq (g := W.place.active Y) (h := W.contracted Y zR zC)
      rfl (W.contracted_top Y zR zC sch hc)).symm a.2.val.2.2.val.val

include hc in
theorem fine_labels :
    let x := W.packInput Y sch zR zC hc a
    rowIndex (g := W.place.active Y) x (W.thin Y) = a.2.val.1 ∧
    colIndex (g := W.place.active Y) x (W.thin Y) = a.2.val.2.1 ∧
    ticket (W.place.signs Y) x = W.fineMask Y sch zR zC hc a := by
  have h := (W.registerEquiv_iff Y sch zR zC hc a.1 _ a.2).mp
    ((W.registerEquiv Y sch zR zC hc a.1).apply_symm_apply a.2)
  refine ⟨h.1,h.2.1,?_⟩
  rw [fineMask,← h.2.2,matchIndex]
  exact (Packet.lift_back _ _ _).symm

include hc in
theorem fine_coordinates :
    Inbound.Physical (W.packInput Y sch zR zC hc a) (wire (W.fineMask Y sch zR zC hc a)) := by
  rw [← (W.fine_labels Y sch zR zC hc a).2.2]
  exact ticket_physical (W.place.signs Y) _ (W.thin Y)

include hc in
theorem fine_nonzero :
    lookup (W.place.signs Y) (W.packInput Y sch zR zC hc a)
      (chain (W.packInput Y sch zR zC hc a) 0) a.2.val.1 a.2.val.2.1
      (W.fineMask Y sch zR zC hc a) ≠ 0 := by
  obtain ⟨hr,hu,hb⟩ := W.fine_labels Y sch zR zC hc a
  rw [← hr,← hu,← hb,Slice.own_lookup (W.place.signs Y) (W.thin Y) s (fun _ _ => rfl),
    if_pos rfl]
  exact one_ne_zero

include hc in
theorem fine_bits :
    (W.packInput Y sch zR zC hc a).bits =
      readBits (W.place.active Y) W.rowsN W.colsN (W.fineMask Y sch zR zC hc a) :=
  (lookup_bits _ _ (W.fine_nonzero Y sch zR zC hc a)).symm

include hc in
theorem fine_shape :
    (W.packInput Y sch zR zC hc a).shape =
      readShape (W.place.active Y) W.rowsN W.colsN a.2.val.1 a.2.val.2.1
        (W.fineMask Y sch zR zC hc a) :=
  (lookup_shape _ _ (W.fine_nonzero Y sch zR zC hc a)).symm

theorem grouped_bits :
    a.1.bits = readBits (W.contracted Y zR zC) (W.runs false) (W.runs true) a.2.val.2.2.val.val :=
  (lookup_bits (W.contracted_signs Y zR zC) a.1 (K := chain a.1 0)
    (P := a.2.val.1) (S := a.2.val.2.1) (b := a.2.val.2.2.val.val) a.2.property).symm

theorem grouped_shape :
    a.1.shape = readShape (W.contracted Y zR zC) (W.runs false) (W.runs true)
      a.2.val.1 a.2.val.2.1 a.2.val.2.2.val.val :=
  (lookup_shape (W.contracted_signs Y zR zC) a.1 (K := chain a.1 0)
    (P := a.2.val.1) (S := a.2.val.2.1) (b := a.2.val.2.2.val.val) a.2.property).symm

include hc in
/-- The fields carrying data are the prefix counts and tableau prefixes.
The nonzero certificate is used only in the propositional fields. -/
def directPack : (W.place.active Y).OpenInput W.rowsN W.colsN where
  bits := readBits (W.place.active Y) W.rowsN W.colsN (W.fineMask Y sch zR zC hc a)
  shape := readShape (W.place.active Y) W.rowsN W.colsN a.2.val.1 a.2.val.2.1
    (W.fineMask Y sch zR zC hc a)
  start := by rw [← fine_shape];exact Geometry.Cut.start _
  finish i hi := by rw [← fine_shape];exact Geometry.Cut.finish _ i hi
  link i e h := by rw [← fine_bits,← fine_shape];exact Geometry.Cut.link _ _ _ h

include hc in
theorem directPack_eq : W.directPack Y sch zR zC hc a = W.packInput Y sch zR zC hc a :=
  Geometry.Cut.ext (W.fine_bits Y sch zR zC hc a).symm (W.fine_shape Y sch zR zC hc a).symm

include hc in
theorem directPack_injective : Function.Injective (W.directPack Y sch zR zC hc) := by
  simp_rw [show W.directPack Y sch zR zC hc = W.packInput Y sch zR zC hc from
    funext (W.directPack_eq Y sch zR zC hc)]
  exact W.pack_injective Y sch zR zC hc

include hc in
theorem expand_direct (v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ) :
    W.expandInput Y sch zR zC hc v =
      ∑ z : W.PreparedInput Y zR zC, (v z.1 *
        Inbound.prepared (W.contracted_signs Y zR zC) z.1 z.2.val) •
        (Pi.single (W.directPack Y sch zR zC hc z) 1 :
          (W.place.active Y).OpenInput W.rowsN W.colsN → ℂ) := by
  funext x
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Pi.single_apply,
    W.directPack_eq Y sch zR zC hc]
  by_cases mem : x ∈ Set.range (W.packInput Y sch zR zC hc)
  · obtain ⟨z,rfl⟩ := mem
    rw [expandInput_on,Fintype.sum_eq_single z]
    · simp
    · intro t ne
      rw [if_neg (fun h => ne ((W.pack_injective Y sch zR zC hc h).symm)),mul_zero]
  rw [expandInput_off W Y sch zR zC hc x _ mem]
  exact (Finset.sum_eq_zero fun z _ => by
    rw [if_neg (fun e => mem ⟨z,e.symm⟩),mul_zero]).symm

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
