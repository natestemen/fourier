import Fourier.StaircaseEndOrdinal
import Fourier.StaircaseCauchyRunInput

/-!
# A logarithmic-depth query procedure for strip slots

At each query row the number of preceding cells in a diagram is a sum
over its column runs. Subtract the two areas in the known direction of
growth. This locates one lexicographic slot of the change by a fixed
number of comparisons, even for a strip much longer than the run list.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan.Lookup
open RectangleSchedule Sweep Finset YoungDiagram Cauchy.Cuts.Runs

variable {a : FiniteExterior.Plan} {A B : YoungDiagram} {L U : ListAt a} {b : ℕ}

def area (L : ListAt a) (i : ℕ) :=
  ∑ z, min i (L z).height * (L z).width

def row (L : ListAt a) (i : ℕ) :=
  ∑ z, if i < (L z).height then (L z).width else 0

theorem area_step (L : ListAt a) (i : ℕ) : area L (i+1) = area L i + row L i := by
  rw [area,area,row,← sum_add_distrib]
  refine sum_congr rfl fun z _ => ?_
  by_cases h : i < (L z).height
  · rw [min_eq_left h,min_eq_left h.le,if_pos h,Nat.succ_mul]
  · rw [min_eq_right (by omega),min_eq_right (not_lt.mp h),if_neg h,Nat.add_zero]

theorem prefix_step (D : YoungDiagram) (i : ℕ) :
    #(prefixRows D.cells (i+1)) = #(prefixRows D.cells i) + D.rowLen i := by
  let R := D.cells.filter (fun x => x.1 = i)
  have len : R.card = D.rowLen i := by
    rw [← card_range (D.rowLen i)]
    refine card_bij (fun x _ => x.2) ?_ ?_ ?_
    · intro x hx
      obtain ⟨mem,e⟩ := mem_filter.mp hx
      rw [mem_range,← e]
      exact mem_iff_lt_rowLen.mp mem
    · intro x hx y hy e
      exact Prod.ext ((mem_filter.mp hx).2.trans (mem_filter.mp hy).2.symm) e
    · intro j hj
      exact ⟨(i,j),mem_filter.mpr ⟨mem_iff_lt_rowLen.mpr (mem_range.mp hj),rfl⟩,rfl⟩
  have step : prefixRows D.cells (i+1) = prefixRows D.cells i ∪ R := by
    ext x
    simp only [prefixRows,R,mem_union,mem_filter,← and_or_left]
    exact and_congr_right fun _ => by omega
  have sep : Disjoint (prefixRows D.cells i) R :=
    disjoint_left.mpr fun _ hx hy => (mem_filter.mp hx).2.ne (mem_filter.mp hy).2
  rw [step,card_union_of_disjoint sep,len]

theorem areas (ok : Describes a A L) (i : ℕ) : area L i = #(prefixRows A.cells i) := by
  induction i with
  | zero => simp [area,prefixRows]
  | succ i ih => rw [area_step,prefix_step,ih,ok.rows];rfl

theorem difference (sub : A ≤ B) (lo : Describes a A L) (hi : Describes a B U) (i : ℕ) :
    area U i - area L i = #(prefixRows (B.cells \ A.cells) i) := by
  have inc : prefixRows A.cells i ⊆ prefixRows B.cells i :=
    fun _ h => mem_filter.mpr ⟨cells_subset_iff.mpr sub (mem_filter.mp h).1,(mem_filter.mp h).2⟩
  rw [areas hi,areas lo,← card_sdiff_of_subset inc]
  congr 1
  ext x
  simp only [prefixRows,mem_filter,mem_sdiff]
  tauto

theorem all_rows (cap : B.card ≤ b) (A : YoungDiagram) :
    prefixRows (B.cells \ A.cells) b = B.cells \ A.cells :=
  filter_true_of_mem fun _ h =>
    (Contents.Shape.cell_bounds (⟨B,rfl⟩ : Contents.Shape B.card) (mem_sdiff.mp h).1).1.trans_le cap

def locate (test : ℕ → Prop) : ℕ → ℕ → ℕ
  | 0,j => j
  | d+1,j => locate test d (if test (j+2^d) then j else j+2^d)

theorem locate_at (test : ℕ → Prop) (x : ℕ) (cut : ∀ j, test j ↔ x < j) (d j : ℕ)
    (lo : j ≤ x) (hi : x < j+2^d) : locate test d j = x := by
  induction d generalizing j with
  | zero => simp only [locate];rw [pow_zero] at hi;omega
  | succ d ih =>
    rw [locate,cut]
    rw [pow_succ] at hi
    split <;> apply ih <;> omega

def slot (L U : ListAt a) (b z : ℕ) : Cell :=
  if z < area U b - area L b then
    let i := locate (fun j => z < area U j - area L j) a.d 0
    (i+1, row L i + (z-(area U i-area L i)) + 1)
  else (0,0)

theorem slot_at (sub : A ≤ B) (lo : Describes a A L) (hi : Describes a B U)
    (cap : B.card ≤ b) (bits : b < 2^a.d) (z : ℕ) :
    slot L U b z = Store.position (B.cells \ A.cells) z := by
  let F := B.cells \ A.cells
  rw [slot,Store.position,difference sub lo hi,all_rows cap]
  split
  · next h =>
    let i : Fin F.card := ⟨z,h⟩
    let x := (Store.sorted F i).val
    have mem : x ∈ F := (Store.sorted F i).property
    have inB := mem_sdiff.mp mem
    have low : A.rowLen x.1 ≤ x.2 := le_of_not_gt (fun e => inB.2 (mem_iff_lt_rowLen.mpr e))
    have small : x.1 < B.card := (Contents.Shape.cell_bounds (⟨B,rfl⟩ : Contents.Shape B.card) inB.1).1
    have cut (j) : z < area U j - area L j ↔ x.1 < j := by
      rw [difference sub lo hi]
      exact threshold F i j
    have found := locate_at _ x.1 cut a.d 0 (Nat.zero_le _) (by omega)
    rw [found]
    have eq : z = #(prefixRows F x.1) + (x.2-A.rowLen x.1) := rank i
    change (x.1+1,row L x.1 + (z-(area U x.1-area L x.1)) + 1) = (x.1+1,x.2+1)
    have line : row L x.1 = A.rowLen x.1 := (lo.rows x.1).symm
    rw [line,difference sub lo hi]
    change (x.1+1,A.rowLen x.1 + (z-#(prefixRows F x.1)) + 1) = _
    exact Prod.ext rfl (by simp only;omega)
  · rfl

end Fourier.Staircase.Profile.EdgeScan.Lookup
