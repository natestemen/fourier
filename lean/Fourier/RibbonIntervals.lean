import Fourier.RibbonPhases
import Mathlib.Data.Int.Interval

/-!
# Sweeping shared endpoints of integer intervals

The cut set may be any common refinement of the starts and one-past
ends. Splitting at these cuts partitions each list into whole cells,
on which all membership bits are constant.
-/

noncomputable section
namespace Fourier.DiagramWindow.Ribbon.Sweep
open Finset
open scoped Classical

def starts (A : Finset ℤ) := A.filter (fun z => z - 1 ∉ A)
def ends (A : Finset ℤ) := A.filter (fun z => z + 1 ∉ A)
def cuts (A : Finset ℤ) := starts A ∪ (ends A).image (· + 1)

variable {J A : Finset ℤ} {l r z : ℤ}

def nextCut (J : Finset ℤ) (l : ℤ) :=
  if h : (J.filter (l < ·)).Nonempty then (J.filter (l < ·)).min' h else l

def cell (J : Finset ℤ) (l : ℤ) := Ico l (nextCut J l)

theorem next_le (hr : r ∈ J) (lt : l < r) : nextCut J l ≤ r := by
  have m : r ∈ J.filter (l < ·) := mem_filter.mpr ⟨hr,lt⟩
  rw [nextCut,dif_pos ⟨r,m⟩]
  exact min'_le _ _ m

theorem disjoint (hl : l ∈ J) (hr : r ∈ J) (ne : l ≠ r) :
    Disjoint (cell J l) (cell J r) := by
  refine disjoint_left.mpr fun z hz hz' => ?_
  have := mem_Ico.mp hz
  have := mem_Ico.mp hz'
  rcases lt_or_gt_of_ne ne with lt|gt
  · have := next_le hr lt; omega
  · have := next_le hl gt; omega

theorem cover (ref : cuts A ⊆ J) (hz : z ∈ A) : ∃ l ∈ J, z ∈ cell J l := by
  have h : A.Nonempty := ⟨z,hz⟩
  have low : A.min' h ∈ J := by
    apply ref
    exact mem_union_left _ (mem_filter.mpr ⟨min'_mem _ _,fun m =>
      (show A.min' h - 1 < A.min' h by omega).not_ge (A.min'_le _ m)⟩)
  have high : A.max' h + 1 ∈ J := by
    apply ref
    exact mem_union_right _ (mem_image_of_mem _ (mem_filter.mpr ⟨max'_mem _ _,fun m =>
      (show A.max' h < A.max' h + 1 by omega).not_ge (A.le_max' _ m)⟩))
  let T := J.filter (· ≤ z)
  have ht : T.Nonempty := ⟨A.min' h,mem_filter.mpr ⟨low,A.min'_le _ hz⟩⟩
  let l := T.max' ht
  have ml : l ∈ T := T.max'_mem ht
  obtain ⟨jl,lz⟩ := mem_filter.mp ml
  refine ⟨l,jl,mem_Ico.mpr ⟨lz,?_⟩⟩
  have hm : (J.filter (l < ·)).Nonempty := ⟨A.max' h+1,
    mem_filter.mpr ⟨high,lz.trans_lt ((A.le_max' _ hz).trans_lt (by omega))⟩⟩
  rw [nextCut,dif_pos hm]
  obtain ⟨jp,lt⟩ := mem_filter.mp (min'_mem _ hm)
  exact lt_of_not_ge fun hle => lt.not_ge (T.le_max' _ (mem_filter.mpr ⟨jp,hle⟩))

theorem across (ref : cuts A ⊆ J) (no : z ∉ J) : z ∈ A ↔ z-1 ∈ A := by
  constructor
  · intro m
    by_contra hn
    exact no (ref (mem_union_left _ (mem_filter.mpr ⟨m,hn⟩)))
  · intro m
    by_contra hn
    apply no
    apply ref
    refine mem_union_right _ (mem_image.mpr ⟨z-1,mem_filter.mpr ⟨m,?_⟩,by omega⟩)
    simpa using hn

theorem constant (ref : cuts A ⊆ J) (hz : z ∈ cell J l) : z ∈ A ↔ l ∈ A := by
  obtain ⟨lo,hi⟩ := mem_Ico.mp hz
  obtain ⟨n,rfl⟩ : ∃ n : ℕ, z = l + n := ⟨(z-l).toNat,by omega⟩
  clear hz lo
  induction n with
  | zero => simp
  | succ n ih =>
    have no : l + ((n+1 : ℕ) : ℤ) ∉ J := fun m => hi.not_ge (next_le m (by omega))
    rw [across ref no,show l + ((n+1 : ℕ) : ℤ) - 1 = l + n by omega]
    exact ih (by omega)

theorem partition (ref : cuts A ⊆ J) : (J ∩ A).biUnion (cell J) = A := by
  ext z
  rw [mem_biUnion]
  constructor
  · rintro ⟨l,hl,hz⟩
    exact (constant ref hz).mpr (mem_inter.mp hl).2
  · intro hz
    obtain ⟨l,hl,m⟩ := cover ref hz
    exact ⟨l,mem_inter.mpr ⟨hl,(constant ref m).mp hz⟩,m⟩

theorem sweep (ref : cuts A ⊆ J) (f : ℤ → ℕ) :
    (∑ z ∈ A, f z) = ∑ l ∈ J ∩ A, ∑ z ∈ cell J l, f z := by
  conv_lhs => rw [← partition ref]
  exact sum_biUnion (fun _ hl _ hr ne => disjoint (mem_inter.mp hl).1 (mem_inter.mp hr).1 ne)

end Fourier.DiagramWindow.Ribbon.Sweep
