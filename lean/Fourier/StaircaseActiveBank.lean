import Fourier.StaircaseActiveBoundary
import Fourier.StaircaseExchangeCompressedCut

/-!
# Pending Clifford word at actual open-array addresses

The stored hit tape runs in reverse sweep order, while the pending
circuit numbers its two banks in row-major order. Wire selection
converts between the two orders for free. It is independent of the
real lengths and of both endpoint shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.TapeOrder
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {c q : ℕ}

def slot (b : Bool) (k : Fin (c*q)) : Array.Slot :=
  let ij : Fin c × Fin q := finProdFinEquiv.symm k
  ⟨b,ij.1.val,ij.2.val⟩

theorem listed (b : Bool) (k : Fin (c*q)) : slot b k ∈ Array.order c q := by
  let ij : Fin c × Fin q := finProdFinEquiv.symm k
  have e : slot b k ∈ Array.bank c ij.2 b :=
    List.mem_map.mpr ⟨ij.1.val,List.mem_range.mpr ij.1.isLt,rfl⟩
  refine List.mem_flatMap.mpr ⟨ij.2.val,List.mem_range.mpr ij.2.isLt,List.mem_append.mpr ?_⟩
  cases b
  · exact Or.inl e
  · exact Or.inr e

def address (b : Bool) (k : Fin (c*q)) := (index (slot b k) (listed b k)).hit

theorem valid (b : Bool) (k : Fin (c*q)) :
    (address b k).val < (Array.order c q).reverse.length := by
  rw [List.length_reverse,Array.order_length]
  exact (address b k).isLt

theorem found (b : Bool) (k : Fin (c*q)) :
    (Array.order c q).reverse[(address b k).val]'(valid b k) = slot b k :=
  List.getElem_idxOf (valid b k)

theorem unique {b e : Bool} {i j : Fin (c*q)} (h : address b i = address e j) :
    b = e ∧ i = j := by
  have eq : slot b i = slot e j := by
    rw [← found,← found]
    exact congrArg (Array.order c q).reverse.get (Fin.ext (congrArg (@Fin.val (2*c*q)) h))
  simp only [slot,Array.Slot.mk.injEq] at eq
  exact ⟨eq.1,finProdFinEquiv.symm.injective (Prod.ext (Fin.ext eq.2.1) (Fin.ext eq.2.2))⟩

def keys (c q : ℕ) : Fin (c*q+c*q) ↪ Fin (2*c*q) where
  toFun := Fin.append (address false) (address true)
  inj' := by
    intro i j h
    cases i using Fin.addCases <;> cases j using Fin.addCases <;>
      simp only [Fin.append_left,Fin.append_right] at h
    · exact congrArg _ (unique h).2
    · exact (Bool.false_ne_true (unique h).1).elim
    · exact (Bool.false_ne_true (unique h).1.symm).elim
    · exact congrArg _ (unique h).2

variable (B : Banks c) {l : List Cell} (T : BitTable l)

theorem extract (b : Bool) (k : Fin (c*q)) :
    pending B q (Array.order c q) T (address b k) = pick B T (slot b k) := by
  rw [pending,dif_pos (valid b k),found]

theorem decode :
    pending B q (Array.order c q) T ∘ keys c q =
      Fin.append (Pending.bank c q 0 B.low T) (Pending.bank c q B.low B.high T) := by
  funext i
  cases i using Fin.addCases with
  | left i =>
    by_cases e : (finProdFinEquiv.symm i : Fin c × Fin q).1.val < B.low <;>
      simp only [Function.comp_apply,keys,Function.Embedding.coeFn_mk,Fin.append_left,
        extract,pick,actual,Array.active,slot,Bool.false_eq_true,
        ↓reduceIte,Array.sectionAt,Pending.bank,Pending.readBit,e]
  | right i =>
    by_cases e : (finProdFinEquiv.symm i : Fin c × Fin q).1.val < B.high <;>
      simp only [Function.comp_apply,keys,Function.Embedding.coeFn_mk,Fin.append_right,
        extract,pick,actual,Array.active,slot,
        ↓reduceIte,Array.sectionAt,Pending.bank,Pending.readBit,e]

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.TapeOrder
