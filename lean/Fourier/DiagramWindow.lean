import Fourier.Boundary
import Fourier.WindowUnitary
import Fourier.ShapeCount

/-!
# From geometric strips to the interlacing window

Use the actual skew cells of Young diagrams. A vertical strip has at
most one cell per row, and a horizontal strip at most one per column.
Either legal side of an open crossing supplies its common interlacing
data. The same table works for every choice of the interior shape.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.DiagramWindow
open YoungDiagram Boundary

def Vertical (L U : YoungDiagram) : Prop :=
  L ≤ U ∧ ∀ i j k : ℕ, (i,j) ∈ U → (i,j) ∉ L → (i,k) ∈ U → (i,k) ∉ L → j = k

def Horizontal (L U : YoungDiagram) : Prop :=
  L ≤ U ∧ ∀ i j k : ℕ, (i,k) ∈ U → (i,k) ∉ L → (j,k) ∈ U → (j,k) ∉ L → i = j

variable {L U R S K T : YoungDiagram}

theorem contained : L ≤ U ↔ ∀ i, L.rowLen i ≤ U.rowLen i := by
  constructor
  · intro h i
    by_contra! lt
    exact (lt_irrefl _) (mem_iff_lt_rowLen.mp (h (mem_iff_lt_rowLen.mpr lt)))
  · rintro h ⟨i,j⟩ hi
    exact mem_iff_lt_rowLen.mpr ((mem_iff_lt_rowLen.mp hi).trans_le (h i))

theorem vertical_iff : Vertical L U ↔
    ∀ i, L.rowLen i ≤ U.rowLen i ∧ U.rowLen i ≤ L.rowLen i + 1 := by
  simp only [Vertical, contained, mem_iff_lt_rowLen]
  constructor
  · rintro ⟨h,e⟩ i
    refine ⟨h i, ?_⟩
    by_contra! ht
    have := e i (L.rowLen i) (L.rowLen i + 1) (by omega) (by omega) ht (by omega)
    omega
  · exact fun h => ⟨fun i => (h i).1, fun i j k => by have := h i; omega⟩

theorem horizontal_iff : Horizontal L U ↔
    ∀ i, L.rowLen i ≤ U.rowLen i ∧ U.rowLen (i+1) ≤ L.rowLen i := by
  simp only [Horizontal, contained, mem_iff_lt_rowLen]
  constructor
  · rintro ⟨h,e⟩ i
    refine ⟨h i, ?_⟩
    by_contra! ht
    have := e i (i+1) (L.rowLen i) (ht.trans_le (U.rowLen_anti _ _ (by omega)))
      (lt_irrefl _) ht (not_lt.mpr (L.rowLen_anti _ _ (by omega)))
    omega
  · intro h
    refine ⟨fun i => (h i).1, ?_⟩
    intro i j k a b c d
    rcases lt_trichotomy i j with lt | he | gt
    · exact (b (c.trans_le ((U.rowLen_anti _ _ lt).trans (h i).2))).elim
    · exact he
    · exact (d (a.trans_le ((U.rowLen_anti _ _ gt).trans (h j).2))).elim

def Compatible (R S : YoungDiagram) : Prop :=
  ∀ i, R.rowLen i ≤ S.rowLen i + 1 ∧ S.rowLen (i+1) ≤ R.rowLen i

theorem valley (v : Vertical K R) (h : Horizontal K S) : Compatible R S := by
  intro i
  have := vertical_iff.mp v i
  have := horizontal_iff.mp h i
  omega

theorem peak (v : Vertical S T) (h : Horizontal R T) : Compatible R S := by
  intro i
  have := vertical_iff.mp v i
  have := vertical_iff.mp v (i+1)
  have := horizontal_iff.mp h i
  omega

/-- Each occupied old row meets the forced and blocked constraints,
and these constraints suffice once the old strip is vertical. -/
theorem valley_iff (v : Vertical K R) :
    Horizontal K S ↔ Compatible R S ∧
      (∀ i, R.rowLen i = S.rowLen i + 1 → K.rowLen i + 1 = R.rowLen i) ∧
      (∀ i, R.rowLen i = S.rowLen (i+1) → K.rowLen i = R.rowLen i) := by
  rw [horizontal_iff]
  unfold Compatible
  constructor
  · intro h
    refine ⟨?_, ?_, ?_⟩ <;> intro i <;> have := h i <;> have := vertical_iff.mp v i <;> omega
  · rintro ⟨c,a,b⟩ i
    have := c i
    have := a i
    have := b i
    have := vertical_iff.mp v i
    omega

theorem peak_iff (v : Vertical S T) :
    Horizontal R T ↔ Compatible R S ∧
      (∀ i, R.rowLen i = S.rowLen i + 1 → T.rowLen i = S.rowLen i + 1) ∧
      (∀ i, R.rowLen i = S.rowLen (i+1) → T.rowLen (i+1) = S.rowLen (i+1)) := by
  rw [horizontal_iff]
  unfold Compatible
  constructor
  · intro h
    refine ⟨?_, ?_, ?_⟩ <;> intro i <;> have := h i <;> have := vertical_iff.mp v i <;>
      have := vertical_iff.mp v (i+1) <;> omega
  · rintro ⟨c,a,b⟩ i
    have := c i
    have := a i
    have := b i
    have := vertical_iff.mp v i
    have := vertical_iff.mp v (i+1)
    omega

def nodes (h : Compatible R S) : Nodes (R.card + S.card) :=
  ofRows (fun i => R.rowLen i.val) (fun i => S.rowLen i.val)
    (fun _ _ he => R.rowLen_anti _ _ he) (fun _ _ he => S.rowLen_anti _ _ he) fun i => h i.val

theorem padded (R S : YoungDiagram) :
    R.rowLen (R.card + S.card) = 0 ∧ S.rowLen (R.card + S.card) = 0 := by
  have zero (D : YoungDiagram) (i : ℕ) (hi : D.card ≤ i) : D.rowLen i = 0 := by
    by_contra! hn
    have hc := Contents.Shape.cell_bounds (⟨D,rfl⟩ : Contents.Shape D.card)
      (i := i) (j := 0) (mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hn))
    exact hi.not_gt hc.1
  exact ⟨zero R _ (by omega),zero S _ (by omega)⟩

/-- Every exterior degree of the normalized window on these diagrams
is unitary, including empty sectors and forced coincidences. -/
theorem unitary (h : Compatible R S) (k : ℕ) :
    let A := (nodes h).table.normalized.block k
    Aᴴ * A = 1 ∧ A * Aᴴ = 1 :=
  (nodes h).interlaced.unitary k

end Fourier.DiagramWindow
