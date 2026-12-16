import Fourier.RibbonUnitary
import Fourier.SquareCauchy

/-!
# The two endpoint lists of a skew ribbon

An occupied row gives one horizontal segment. A link from row i+1
to row i exists precisely when those segments share a column. With
no square this column is unique. The bottom and top rows of each
component give a strictly interlacing pair of endpoint lists.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Contents YoungDiagram Strip

def Thin (K B : YoungDiagram) : Prop :=
  K ≤ B ∧ ∀ i, B.rowLen (i+1) ≤ K.rowLen i + 1

variable {K B R S : YoungDiagram}

theorem thin_of_first (v : Vertical K R) (w : Horizontal R B) : Thin K B := by
  refine ⟨v.1.trans w.1,fun i => ?_⟩
  exact (horizontal_iff.mp w i).2.trans (vertical_iff.mp v i).2

theorem thin_of_last (w : Horizontal K S) (v : Vertical S B) : Thin K B := by
  refine ⟨w.1.trans v.1,fun i => ?_⟩
  exact (vertical_iff.mp v (i+1)).2.trans (Nat.succ_le_succ (horizontal_iff.mp w i).2)

variable (K B)

def active : Finset ℕ :=
  (Finset.range B.card).filter (fun i => K.rowLen i < B.rowLen i)

def links : Finset ℕ := (active K B).filter (fun i => K.rowLen i < B.rowLen (i+1))

def starts := active K B \ links K B

def ends := active K B \ (links K B).image Nat.succ

def low (i : ℕ) : ℤ := (K.rowLen i : ℤ) - i

def high (i : ℕ) : ℤ := (B.rowLen i : ℤ) - i

theorem low_decreasing : StrictAnti (low K) := by
  intro i j h
  have := K.rowLen_anti _ _ h.le
  unfold low
  omega

theorem high_decreasing : StrictAnti (high B) := low_decreasing B

@[simp] theorem active_iff (i : ℕ) : i ∈ active K B ↔ K.rowLen i < B.rowLen i := by
  rw [active,Finset.mem_filter,Finset.mem_range]
  refine and_iff_right_of_imp fun lt => ?_
  exact (Shape.cell_bounds (⟨B,rfl⟩ : Shape B.card)
    (i := i) (j := K.rowLen i) (mem_iff_lt_rowLen.mpr lt)).1

@[simp] theorem links_iff (i : ℕ) : i ∈ links K B ↔ K.rowLen i < B.rowLen (i+1) := by
  rw [links,Finset.mem_filter,active_iff]
  exact and_iff_right_of_imp fun lt => lt.trans_le (B.rowLen_anti _ _ (Nat.le_succ _))

theorem up_active : (links K B).image Nat.succ ⊆ active K B := by
  intro j hj
  obtain ⟨i,hi,rfl⟩ := Finset.mem_image.mp hj
  exact (active_iff K B _).mpr
    ((K.rowLen_anti _ _ (Nat.le_succ i)).trans_lt ((links_iff K B i).mp hi))

theorem endpoint_card : (starts K B).card = (ends K B).card := by
  rw [starts,ends,Finset.card_sdiff_of_subset (show links K B ⊆ active K B from
    Finset.filter_subset _ _),Finset.card_sdiff_of_subset (up_active K B),
    Finset.card_image_of_injective _ Nat.succ_injective]

/-- Follow the unique chain of up steps. -/
def top : ℕ → ℕ
  | 0 => 0
  | i+1 => if i ∈ links K B then top i else i+1

theorem top_le (i : ℕ) : top K B i ≤ i := by
  induction i with
  | zero => exact le_rfl
  | succ i ih => rw [top]; split <;> omega

theorem top_end (i : ℕ) (hi : i ∈ active K B) : top K B i ∈ ends K B := by
  induction i with
  | zero => simp [ends,top,hi]
  | succ i ih =>
    rw [top]
    split
    · rename_i link
      exact ih ((Finset.mem_filter.mp link).1)
    · rename_i no
      exact Finset.mem_sdiff.mpr ⟨hi,by simpa using no⟩

theorem top_separated {i j : ℕ} (hi : i ∈ starts K B) (lt : i < j) :
    i < top K B j := by
  induction j with
  | zero => omega
  | succ j ih =>
    rw [top]
    split
    · rename_i link
      exact ih (lt_of_le_of_ne (Nat.le_of_lt_succ lt) (fun e =>
        (Finset.mem_sdiff.mp hi).2 (e.symm ▸ link)))
    · exact lt

abbrev Component := OrderDual ↥(starts K B)

def upperRow : Component K B ≃ ↥(ends K B) := by
  refine Equiv.ofBijective
    (fun i => ⟨top K B (OrderDual.ofDual i).val,
      top_end K B _ (Finset.mem_sdiff.mp (OrderDual.ofDual i).property).1⟩)
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨?_,?_⟩)
  · intro i j e
    let a := OrderDual.ofDual i
    let b := OrderDual.ofDual j
    have eq : top K B a.val = top K B b.val := congrArg Subtype.val e
    apply OrderDual.ofDual.injective
    apply Subtype.ext
    change a.val = b.val
    rcases lt_trichotomy a.val b.val with lt|same|gt
    · have := top_separated K B a.property lt
      have := top_le K B a.val
      omega
    · exact same
    · have := top_separated K B b.property gt
      have := top_le K B b.val
      omega
  · exact (Fintype.card_congr (OrderDual.ofDual : Component K B ≃ ↥(starts K B))).trans
      (by rw [Fintype.card_coe,Fintype.card_coe,endpoint_card])

def x (i : Component K B) : ℝ := high B (upperRow K B i).val
def y (i : Component K B) : ℝ := low K (OrderDual.ofDual i).val

theorem interlaced : Cauchy.Square.Strict (x K B) (y K B) := by
  refine ⟨fun _ _ hij => Int.cast_lt.mpr (low_decreasing K hij),?_,?_⟩
  · intro i
    let a := OrderDual.ofDual i
    apply Int.cast_lt.mpr
    have inc := (active_iff K B a.val).mp (Finset.mem_sdiff.mp a.property).1
    have ab := top_le K B a.val
    have := B.rowLen_anti _ _ ab
    change (K.rowLen a.val : ℤ) - a.val < (B.rowLen (top K B a.val) : ℤ) - top K B a.val
    omega
  · intro i j hij
    let a := OrderDual.ofDual i
    let b := OrderDual.ofDual j
    have no : B.rowLen (b.val+1) ≤ K.rowLen b.val :=
      not_lt.mp (mt (links_iff K B _).mpr (Finset.mem_sdiff.mp b.property).2)
    have ab := top_separated K B b.property (show b.val < a.val from hij)
    have := B.rowLen_anti (b.val+1) (top K B a.val) ab
    apply Int.cast_lt.mpr
    change (B.rowLen (top K B a.val) : ℤ) - top K B a.val < (K.rowLen b.val : ℤ) - b.val
    omega

end Fourier.DiagramWindow.Ribbon
