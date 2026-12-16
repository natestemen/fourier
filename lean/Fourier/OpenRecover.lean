import Fourier.OpenHits

/-!
# Clearing the grouped input by prefix counts

The mask fixes all table entries and both old rank sequences. Taking
the prefix of each of the two physical tableaux at those ranks recovers
the entire input path. Thus the recycling of the grouped label is
coherent even across different grouped sectors.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Contents Young UnitGrid Young.Cut.Panel Edge EndSpace Young.SignedInduction
variable {g : Geometry} {i j r q : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

theorem row_count (b : g.Pending q 0) (nz : assignment s x b ≠ 0) (hi : i ≤ r) :
    g.boxCount b i 0 = (inputRows x i).card := by
  have h := box_level s (g.firstSeam r q x) (Nat.zero_le q) b ((raw_live s x b).mpr nz) hi
  rwa [Seam.level,firstSeam,transport_shapes,Nat.add_zero] at h

theorem column_count (b : g.Pending q 0) (nz : assignment s x b ≠ 0) (hj : j ≤ q) :
    g.boxCount b 0 j = (chain x j).card := by
  have last := (mono x hj le_rfl).trans_eq (congrArg YoungDiagram.card (final x))
  rw [boxCount,rowRank,← Finset.sum_filter]
  have eq : ((Finset.range (g.rank j)).filter (fun t => wire b t < g.right.card)).card =
      (Finset.range (chain x j).card).card := by
    refine Finset.card_bij (fun t _ => wire b t) ?_
      (fun _ _ _ _ e => image_injective _ e) ?_
    · intro t ht
      obtain ⟨ht,he⟩ := Finset.mem_filter.mp ht
      exact Finset.mem_range.mpr ((threshold s x hj b nz t he).mpr (Finset.mem_range.mp ht))
    · intro a ha
      have h := Finset.mem_range.mp ha
      obtain ⟨t,e⟩ := image_surjective (Young.Cut.base b) a
      have low : wire b t < g.right.card := e.trans_lt (h.trans_le last)
      refine ⟨t,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr ?_,low⟩,e⟩
      exact (threshold s x hj b nz t low).mp (e.trans_lt h)
  simpa only [Finset.sum_const,smul_eq_mul,mul_one,Finset.card_range] using eq

def readShape (g : Geometry) (r q : ℕ) (P : Fill g.left) (S : Fill g.right)
    (b : g.Pending q 0) (i : ℕ) :=
  if i ≤ r then path P (g.boxCount b (r-i) 0)
  else if i ≤ r+q then path S (g.boxCount b 0 (i-r)) else g.right

def readBits (g : Geometry) (r q : ℕ) (b : g.Pending q 0) : BitTable (cells r q) :=
  fun t => decide (g.stripCount b t.val.1 t.val.2 < g.stripCount b t.val.1 (t.val.2+1))

theorem readBits_eq (b : g.Pending q 0) (nz : assignment s x b ≠ 0) :
    readBits g r q b = x.bits := by
  funext t
  obtain ⟨⟨i,j⟩,ht⟩ := t
  obtain ⟨hi,hj⟩ := mem_cells.mp ht
  have h := read_bit s x b nz hi hj
  rw [booked,dif_pos ht] at h
  simp only [readBits]
  cases he : x.bits ⟨(i,j),ht⟩ <;> simp [he] at h ⊢ <;> omega

variable {K : YoungDiagram} {P : Fill g.left} {S : Fill g.right} {b : g.Pending q 0}

theorem lookup_bits (nz : lookup s x K P S b ≠ 0) : readBits g r q b = x.bits := by
  apply readBits_eq s x b
  rw [lookup] at nz
  split at nz
  · exact right_ne_zero_of_mul (right_ne_zero_of_mul nz)
  · contradiction

theorem lookup_shape (nz : lookup s x K P S b ≠ 0) : readShape g r q P S b = x.shape := by
  have ne : assignment s x b ≠ 0 := by
    intro h
    simp [lookup,normalizedMatching,h] at nz
  rw [lookup] at nz
  split at nz
  · have rows : g.rowWave (inputRows x) r P ≠ 0 :=
      left_ne_zero_of_mul (left_ne_zero_of_mul (left_ne_zero_of_mul nz))
    have cols : g.byColumn.rowWave (chain x) q S ≠ 0 :=
      left_ne_zero_of_mul (right_ne_zero_of_mul (left_ne_zero_of_mul nz))
    funext t
    rw [readShape]
    split
    · rename_i le
      have hi : r-t ≤ r := Nat.sub_le _ _
      obtain ⟨bound,eq⟩ := row_prefix P rows hi
      rw [row_count s x b ne hi,path_at P bound,eq,inputRows,Nat.sub_sub_self le]
    · rename_i high
      split
      · rename_i le
        have hj : t-r ≤ q := by omega
        obtain ⟨bound,eq⟩ := row_prefix S cols hj
        rw [column_count s x b ne hj,path_at S bound,eq,chain,Nat.add_sub_of_le (by omega)]
      · exact (x.finish _ (by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols];omega)).symm
  · contradiction

theorem lookup_unique {y : g.OpenInput r q} (hx : lookup s x K P S b ≠ 0)
    (hy : lookup s y K P S b ≠ 0) : x = y :=
  Geometry.Cut.ext ((lookup_bits s x hx).symm.trans (lookup_bits s y hy))
    ((lookup_shape s x hx).symm.trans (lookup_shape s y hy))

end Fourier.RectangleSchedule.Geometry.Inbound

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (x : (W.place.active Y).OpenInput W.rowsN W.colsN)
    {y z : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true)}

include hc in
theorem unique_group (hy : W.coefficient Y sch zR zC hc x y ≠ 0)
    (hz : W.coefficient Y sch zR zC hc x z ≠ 0) : y = z :=
  lookup_unique (W.contracted_signs Y zR zC) y hy hz

abbrev PreparedInput := Σ y, W.Drawn Y zR zC y

include hc in
def packInput (a : W.PreparedInput Y zR zC) :=
  ((W.registerEquiv Y sch zR zC hc a.1).symm a.2).val

include hc in
theorem pack_nonzero (a : W.PreparedInput Y zR zC) :
    W.coefficient Y sch zR zC hc (W.packInput Y sch zR zC hc a) a.1 ≠ 0 :=
  ((W.registerEquiv Y sch zR zC hc a.1).symm a.2).property

include hc in
theorem pack_injective : Function.Injective (W.packInput Y sch zR zC hc) := by
  rintro ⟨y,a⟩ ⟨z,b⟩ h
  have hz : W.coefficient Y sch zR zC hc (W.packInput Y sch zR zC hc ⟨y,a⟩) z ≠ 0 := by
    rw [h];exact W.pack_nonzero Y sch zR zC hc ⟨z,b⟩
  have eq : y = z := W.unique_group Y sch zR zC hc _
    (W.pack_nonzero Y sch zR zC hc ⟨y,a⟩) hz
  subst z
  have he : a = b := (W.registerEquiv Y sch zR zC hc y).symm.injective (Subtype.ext h)
  rw [he]

include hc in
theorem expandInput_on (v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ)
    (a : W.PreparedInput Y zR zC) :
    W.expandInput Y sch zR zC hc v (W.packInput Y sch zR zC hc a) =
      v a.1 * Inbound.prepared (W.contracted_signs Y zR zC) a.1 a.2.val := by
  change ∑ y, v y * W.coefficient Y sch zR zC hc (W.packInput Y sch zR zC hc a) y = _
  rw [Fintype.sum_eq_single a.1]
  · exact congrArg (_ * ·) (W.registerEquiv_weight Y sch zR zC hc a.1 a.2)
  · intro y ne
    have h : W.coefficient Y sch zR zC hc (W.packInput Y sch zR zC hc a) y = 0 :=
      of_not_not fun nz => ne (W.unique_group Y sch zR zC hc _ nz (W.pack_nonzero Y sch zR zC hc a))
    rw [h,mul_zero]

include hc in
theorem expandInput_off (v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ)
    (off : x ∉ Set.range (W.packInput Y sch zR zC hc)) :
    W.expandInput Y sch zR zC hc v x = 0 := by
  change ∑ y, v y * W.coefficient Y sch zR zC hc x y = 0
  apply Finset.sum_eq_zero
  intro y _
  have h : W.coefficient Y sch zR zC hc x y = 0 := by
    by_contra nz
    let a : W.Matched Y sch zR zC hc y := ⟨x,nz⟩
    exact off ⟨⟨y,W.registerEquiv Y sch zR zC hc y a⟩,
      congrArg Subtype.val ((W.registerEquiv Y sch zR zC hc y).symm_apply_apply a)⟩
  rw [h,mul_zero]

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
