import Fourier.StaircaseSweepTrack

/-!
# Strip interval endpoints from the changed boxes alone

For each occupied row the smallest changed column is the inner row
length and one past the largest is the outer length. Only changed
rows are enumerated. All padding is beyond the public area bound,
so its coordinates are independent of the hidden endpoint shapes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.LocalRows
open DiagramWindow DiagramWindow.Ribbon YoungDiagram Contents Finset

variable (E : Finset Cell)

def names := E.image Prod.fst

def first (j : ℕ) :=
  let row := E.filter (fun x => x.1 = j)
  if h : row.Nonempty then row.inf' h Prod.snd else 0

def last (j : ℕ) := E.sup fun x => if x.1 = j then x.2+1 else 0

def index (b i : ℕ) :=
  if h : i < (names E).card then ((names E).orderIsoOfFin rfl ⟨i,h⟩).val else b+i

variable {A B : YoungDiagram}

theorem rows : names (B.cells \ A.cells) = active A B := by
  ext i
  rw [names,mem_image,active_iff]
  constructor
  · rintro ⟨⟨j,k⟩,h,rfl⟩
    have y := mem_iff_lt_rowLen.mp (mem_sdiff.mp h).1
    have x : A.rowLen j ≤ k := le_of_not_gt fun z => (mem_sdiff.mp h).2 (mem_iff_lt_rowLen.mpr z)
    exact x.trans_lt y
  · intro h
    exact ⟨(i,A.rowLen i),mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr h,
      fun e => lt_irrefl _ (mem_iff_lt_rowLen.mp e)⟩,rfl⟩

theorem first_at {j : ℕ} (h : A.rowLen j < B.rowLen j) :
    first (B.cells \ A.cells) j = A.rowLen j := by
  let row := (B.cells \ A.cells).filter (fun x => x.1 = j)
  have hit : (j,A.rowLen j) ∈ row := mem_filter.mpr ⟨mem_sdiff.mpr ⟨mem_iff_lt_rowLen.mpr h,
      fun e => lt_irrefl _ (mem_iff_lt_rowLen.mp e)⟩,rfl⟩
  have hr : row.Nonempty := ⟨_,hit⟩
  rw [first,dif_pos hr]
  apply le_antisymm (inf'_le _ hit)
  apply le_inf'
  rintro ⟨i,k⟩ hx
  obtain ⟨mem,rfl⟩ := mem_filter.mp hx
  exact le_of_not_gt fun e => (mem_sdiff.mp mem).2 (mem_iff_lt_rowLen.mpr e)

theorem last_at {j : ℕ} (h : A.rowLen j < B.rowLen j) :
    last (B.cells \ A.cells) j = B.rowLen j := by
  rw [last]
  apply le_antisymm
  · apply Finset.sup_le
    rintro ⟨i,k⟩ hx
    split
    · next e => change i = j at e;subst i;exact mem_iff_lt_rowLen.mp (mem_sdiff.mp hx).1
    exact Nat.zero_le _
  · have hit : (j,B.rowLen j-1) ∈ B.cells \ A.cells := mem_sdiff.mpr
      ⟨mem_iff_lt_rowLen.mpr (by omega),fun e => by
        have f : B.rowLen j-1 < A.rowLen j := mem_iff_lt_rowLen.mp e
        omega⟩
    exact le_trans (by simp;omega) (Finset.le_sup (f := fun x => if x.1 = j then x.2+1 else 0) hit)

theorem missing {j b : ℕ} (small : B.card ≤ b) (high : b ≤ j) :
    B.rowLen j = 0 := by
  by_contra! nz
  have h : (j,0) ∈ B := mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero nz)
  exact (not_lt.mpr (small.trans high)) (Shape.cell_bounds (⟨B,rfl⟩ : Shape B.card) h).1

variable (sub : Horizontal A B) {b : ℕ} (cap : B.card ≤ b)

include sub cap in
theorem positions (i : ℕ) :
    let E := B.cells \ A.cells
    let j := index E b i
    first E j = A.rowLen j ∧ last E j = B.rowLen j := by
  dsimp only [index]
  split
  · next h =>
    let f := B.cells \ A.cells
    have hr := ((names f).orderIsoOfFin rfl ⟨i,h⟩).property
    have lt := (active_iff A B (((names f).orderIsoOfFin rfl ⟨i,h⟩).val)).mp (by
      rw [← rows]
      exact hr)
    exact ⟨first_at lt,last_at lt⟩
  · have hh : b ≤ b+i := by omega
    have nz := missing cap hh
    have na : A.rowLen (b+i) = 0 := Nat.eq_zero_of_le_zero ((horizontal_iff.mp sub _).1.trans_eq nz)
    have off : ∀ x ∈ B.cells \ A.cells, x.1 ≠ b+i := by
      intro x hx e
      have h := mem_iff_lt_rowLen.mp (mem_sdiff.mp hx).1
      rw [e,nz] at h
      exact (Nat.not_lt_zero _) h
    rw [nz,na,first,dif_neg (by
      rintro ⟨x,hx⟩
      exact off x (mem_filter.mp hx).1 (mem_filter.mp hx).2),last]
    exact ⟨rfl,Nat.eq_zero_of_le_zero (Finset.sup_le fun x hx => by simp [off x hx])⟩

end Fourier.Staircase.Profile.LocalRows
