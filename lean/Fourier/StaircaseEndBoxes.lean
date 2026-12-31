import Fourier.StaircaseEndGroup
import Fourier.StaircaseEndCharge

/-!
# Segment inputs from the one-based coordinate slots

The live flag is always the first stored coordinate, even when the
grouping is by column. The two coordinates are interchanged only
after the padding test.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group
open RectangleSchedule RectangleSchedule.Geometry CliffordT Unsigned Strip Sweep Finset

variable {n h b d r q : ℕ} {H : Geometry} {f : Frontier} {cs : List Cell}

structure Boxes (n d h : ℕ) where
  read : Bits n → Fin h → Cell
  row : ∀ j, Build (d+1) ∅ (fun x => (read x j).1) 0
  col : ∀ j, Build (d+1) ∅ (fun x => (read x j).2) 0
  fits : ∀ x j, (read x j).1 < 2^d ∧ (read x j).2 < 2^d

namespace Boxes
variable (B : Boxes n d h)

def shape (x : Bits n) := LocalRows.unpad (B.read x)

def key (s : Orientation) (j : Fin h) (x : Bits n) :=
  LocalRows.rotate s ((B.read x j).1-1,(B.read x j).2-1)

variable (s : Orientation) (bound : b+h < 2^d)

theorem pred {g : Scalar n} (v : Build (d+1) ∅ g 0) :
    Build (d+1) ∅ (fun x => g x - 1) 4 :=
  (v.sub (Build.literal _ (by rw [pow_succ];have := Nat.two_pow_pos d;omega))).weaken (by decide)

def batch : Segment n (d+1) h where
  live j x := (B.read x j).1
  key j x := (B.key s j x).1
  value j x := (B.key s j x).2
  base := b
  room := by rw [pow_succ]; omega
  flags j := (B.row j).weaken (by decide)
  keys j := by
    cases s <;> simp only [key,LocalRows.rotate,Prod.fst_swap,↓reduceIte,reduceCtorEq]
    · exact pred (B.col j)
    · exact pred (B.row j)
  values j := by
    cases s <;> simp only [key,LocalRows.rotate,Prod.snd_swap,↓reduceIte,reduceCtorEq]
    · exact pred (B.row j)
    · exact pred (B.col j)
  range j x := by
    have e := B.fits x j
    cases s <;> simp only [key,LocalRows.rotate,Prod.snd_swap,↓reduceIte,
      reduceCtorEq,pow_succ] <;> omega

theorem data (x : Bits n) : (B.batch s bound).data x = LocalRows.changed s (B.shape x) := by
  simp only [shape,LocalRows.unpad,LocalRows.changed,image_image,Segment.data,batch,key]
  rfl

theorem count (x : Bits n) : (B.batch s bound).count x = (B.shape x).card := by
  rw [Segment.count,B.data]
  have h : Function.Injective (LocalRows.rotate s) := by
    intro u v eq
    cases s <;> simpa [LocalRows.rotate] using eq
  exact card_image_of_injective _ h

end Boxes

variable (room : Store.count H f ≤ 2*b) (width : sizeBits b ≤ d)

def line (i : Fin f.length) : Boxes (storeSize b) d (H.capacity (f.get i)) where
  read x j := LocalRows.boxes room i x j
  row j := Build.load (width.trans (Nat.le_succ _)) (LocalRows.wires room i j ∘ Fin.castAdd _)
  col j := Build.load (width.trans (Nat.le_succ _)) (LocalRows.wires room i j ∘ Fin.natAdd _)
  fits x j := by
    have le : 2^sizeBits b ≤ 2^d := Nat.pow_le_pow_right (by decide) width
    exact ⟨(Boolean.Compare.value_lt _).trans_le le,(Boolean.Compare.value_lt _).trans_le le⟩

include width in
theorem at_edge (e : RectangleSchedule.Edge) (mem : e ∈ f) :
    ∃ B : Boxes (storeSize b) d (H.capacity e), B.shape = fun x => Reserve.recoverAt room x e := by
  let i : Fin f.length := ⟨f.idxOf e,List.idxOf_lt_length_iff.mpr mem⟩
  have eq : f.get i = e := List.idxOf_get _
  have test : ∃ B : Boxes (storeSize b) d (H.capacity (f.get i)),
      B.shape = fun x => LocalRows.recover room i x :=
    ⟨line room width i,rfl⟩
  rw [eq] at test
  simp only [Reserve.recoverAt,dif_pos mem]
  exact test

end Fourier.Staircase.Profile.EdgeScan.Group
