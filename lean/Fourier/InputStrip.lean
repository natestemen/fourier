import Fourier.OrientedSectors
import Fourier.StripOrders
import Fourier.StarShuffle

/-!
# Reference word of the incoming strip

The finite columns are exactly the increasing signed contents of the
old strip, in physical coordinates. A selected star comes last and
accounts for the extra slot. Both cases include an empty old strip.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.InputStrip

open Boundary Strip Young Young.StripSeed Exterior Equiv StarShuffle YoungDiagram

variable {s : Orientation} {R S : YoungDiagram} {h k : ℕ}
  (c : Compatible (orient s R) (orient s S)) (P : (nodes c).table.normalized.In h)

abbrev lower := (signedIncoming c h P).val

theorem valid : Valid (dualSign s) (lower c P) R := (signedIncoming c h P).property.1

theorem orient_lower : orient s (lower c P) = (incoming c h P).val :=
  orient_twice _ _

theorem selected_star :
    (nodes c).interlaced.star ∈ P.val.val ↔ R.card + 1 = (lower c P).card + h := by
  rw [incoming_star, ← orient_lower, orient_card, orient_card]

private theorem finite_mem (a : (nodes c).Label) (mem : a ∈ P.val.val) (y : ℝ)
    (hy : (nodes c).table.p a = some y) (len : R.card = (lower c P).card + k) :
    y ∈ Set.range ((valid c P).labels len) := by
  obtain ⟨i,hi,he⟩ := (nodes c).col_some a y hy
  have gap := (incoming_row c P a i.val (congrArg Fin.val hi)).mp mem
  rw [← orient_lower] at gap
  let d := (orient s (lower c P)).rowLen i.val
  have hm : (i.val,d) ∈ (orient s R).cells \ (orient s (lower c P)).cells := by
    rw [Finset.mem_sdiff,mem_cells,mem_cells,mem_iff_lt_rowLen,mem_iff_lt_rowLen]
    exact ⟨gap ▸ Nat.lt_succ_self _, lt_irrefl _⟩
  have eq : (nodes c).y i = (d : ℤ) - i.val := by
    change ((orient s R).rowLen i.val : ℤ) - i.val - 1 = _
    unfold d
    omega
  rw [← he,eq]
  cases s with
  | horizontal => exact (valid c P).mem_labels len hm
  | vertical =>
    have hx : (d,i.val) ∈ R.cells \ (lower c P).cells := by
      simpa only [orient,Finset.mem_sdiff,mem_cells,mem_transpose,Prod.swap_prod_mk] using hm
    exact (valid c P).mem_labels len hx

private theorem has_content (a : (nodes c).Label) (ne : a ≠ (nodes c).interlaced.star) :
    ∃ y, (nodes c).table.p a = some y := by
  have hne : (OrderDual.ofDual a).val ≠ 0 := fun e => ne (key_injective c (congrArg Fin.val e))
  change ∃ y, (nodes c).rawCol (OrderDual.ofDual a).val = some y
  generalize (OrderDual.ofDual a).val = i at hne ⊢
  cases i using Fin.cases with
  | zero => exact (hne rfl).elim
  | succ i => exact ⟨_,rfl⟩

private theorem finite_word (len : R.card = (lower c P).card + k)
    (f : Fin k → Fin h) (mono : StrictMono f)
    (ne : ∀ i, word P.val (f i) ≠ (nodes c).interlaced.star) :
    ∀ i, (nodes c).table.normalized.cols P (f i) =
      some ((valid c P).labels len i) := by
  choose w hw using fun i => has_content c _ (ne i)
  have inc : StrictMono w := fun i j hij =>
    ((nodes c).finite_increasing (hw i) (hw j)).mp
      ((P.val.val.orderEmbOfFin P.val.property).strictMono (mono hij))
  have eq : w = (valid c P).labels len := sorted_of_inclusion inc ((valid c P).sorted len)
    fun i => finite_mem c P _ (P.val.val.orderEmbOfFin_mem P.val.property (f i)) _ (hw i) len
  rw [← eq]
  exact hw

theorem ordinary (len : R.card = (lower c P).card + h) :
    (nodes c).table.normalized.cols P = some ∘ (valid c P).labels len := by
  apply funext
  refine finite_word c P len id strictMono_id ?_
  intro i he
  have hm : (nodes c).interlaced.star ∈ P.val.val :=
    he ▸ P.val.val.orderEmbOfFin_mem P.val.property (id i)
  have := (selected_star c P).mp hm
  omega


section WithStar

variable (A : (nodes c).table.normalized.In (k+1)) (len : R.card = (lower c A).card + k)

include len in
theorem star_last :
    word A.val (Fin.last k) = (nodes c).interlaced.star := by
  have hm : (nodes c).interlaced.star ∈ A.val.val := (selected_star c A).mpr (by omega)
  obtain ⟨i,hi⟩ := (A.val.val.orderIsoOfFin A.val.property).surjective ⟨_,hm⟩
  have hi' : word A.val i = (nodes c).interlaced.star := congrArg Subtype.val hi
  exact le_antisymm ((nodes c).star_last _) (hi' ▸
    (A.val.val.orderEmbOfFin A.val.property).monotone i.le_last)

theorem starred :
    (nodes c).table.normalized.cols A = withStar ((valid c A).labels len) := by
  have hn (i : Fin k) : word A.val i.castSucc ≠ (nodes c).interlaced.star := by
    rw [← star_last c A len]
    exact fun h => i.castSucc_ne_last ((A.val.val.orderEmbOfFin A.val.property).injective h)
  funext i
  cases i using Fin.lastCases with
  | last =>
    rw [withStar, Fin.snoc_last]
    change (nodes c).table.p (word A.val (Fin.last k)) = none
    rw [star_last c A len]
    rfl
  | cast i =>
    rw [withStar,Fin.snoc_castSucc]
    exact finite_word c A len Fin.castSucc Fin.strictMono_castSucc hn i

end WithStar
end Fourier.DiagramWindow.InputStrip
