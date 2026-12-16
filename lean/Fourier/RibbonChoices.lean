import Fourier.RibbonEnds

/-!
# Independent choices at the two ends of each ribbon

A vertical strip is determined by a subset of occupied rows. In the
first order all up-step targets are mandatory. In the opposite order
all up-step sources are mandatory. Every subset obeying those
conditions is realized by a unique Young midpoint.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Contents YoungDiagram

variable {K B R S : YoungDiagram}

theorem vertical_rows (v : Vertical K R) (i : ℕ) :
    R.rowLen i = K.rowLen i + if i ∈ active K R then 1 else 0 := by
  have := vertical_iff.mp v i
  simp only [active_iff]
  split <;> omega

theorem vertical_card (v : Vertical K R) : R.card = K.card + (active K R).card := by
  have rows : (R.cells \ K.cells).image Prod.fst = active K R := by
    ext i
    rw [Finset.mem_image,active_iff]
    constructor
    · rintro ⟨⟨a,b⟩,mem,rfl⟩
      simp only [Finset.mem_sdiff,mem_cells,mem_iff_lt_rowLen] at mem
      dsimp
      omega
    · intro lt
      exact ⟨(i,K.rowLen i),Finset.mem_sdiff.mpr
        ⟨mem_iff_lt_rowLen.mpr lt,fun m => (lt_irrefl _) (mem_iff_lt_rowLen.mp m)⟩,rfl⟩
  have inj : Set.InjOn (Prod.fst : ℕ × ℕ → ℕ) ↑(R.cells \ K.cells) := by
    rintro ⟨i,j⟩ hm ⟨a,b⟩ hn e
    change i = a at e
    subst a
    exact Prod.ext rfl (v.2 _ _ _ (Finset.mem_sdiff.mp hm).1 (Finset.mem_sdiff.mp hm).2
      (Finset.mem_sdiff.mp hn).1 (Finset.mem_sdiff.mp hn).2)
  rw [← rows, Finset.card_image_iff.mpr inj,Finset.card_sdiff_of_subset (cells_subset_iff.mpr v.1)]
  exact (Nat.add_sub_of_le (Finset.card_le_card (cells_subset_iff.mpr v.1))).symm

theorem first_unique {D : YoungDiagram} (v : Vertical K R) (w : Vertical K D)
    (e : active K R = active K D) : R = D := by
  have eq (i : ℕ) : R.rowLen i = D.rowLen i := by rw [vertical_rows v,vertical_rows w,e]
  exact le_antisymm (contained.mpr fun i => (eq i).le) (contained.mpr fun i => (eq i).ge)

theorem last_unique {D : YoungDiagram} (v : Vertical S B) (w : Vertical D B)
    (e : active S B = active D B) : S = D := by
  have eq (i : ℕ) : S.rowLen i = D.rowLen i := by
    have he := vertical_rows v i
    rw [vertical_rows w,e] at he
    exact Nat.add_right_cancel he.symm
  exact le_antisymm (contained.mpr fun i => (eq i).le) (contained.mpr fun i => (eq i).ge)

abbrev Choices (A F : Finset ℕ) (h : ℕ) :=
  {J : Finset ℕ // J ⊆ A ∧ F ⊆ J ∧ J.card = h}

def firstRows (v : Vertical K R) (w : Horizontal R B) :
    Choices (active K B) (links K B) (R.card - K.card) := by
  refine ⟨active K R,?_,?_,by rw [vertical_card v,Nat.add_sub_cancel_left]⟩
  · intro i hi
    exact (active_iff _ _ _).mpr (((active_iff _ _ _).mp hi).trans_le ((contained.mp w.1) i))
  · intro i hi
    exact (active_iff _ _ _).mpr (((links_iff _ _ _).mp hi).trans_le (horizontal_iff.mp w i).2)

def lastRows (w : Horizontal K S) (v : Vertical S B) :
    Choices (active K B) ((links K B).image Nat.succ) (B.card - S.card) := by
  refine ⟨active S B,?_,?_,by rw [vertical_card v,Nat.add_sub_cancel_left]⟩
  · intro i hi
    exact (active_iff _ _ _).mpr (((contained.mp w.1) i).trans_lt ((active_iff _ _ _).mp hi))
  · intro j hj
    obtain ⟨i,hi,rfl⟩ := Finset.mem_image.mp hj
    exact (active_iff _ _ _).mpr (((horizontal_iff.mp w i).2).trans_lt ((links_iff _ _ _).mp hi))

private theorem realize (f : ℕ → ℕ) (anti : Antitone f) (bd : ∀ i, f i ≤ B.rowLen i) :
    ∃ D : YoungDiagram, ∀ i, D.rowLen i = f i := by
  let d := List.ofFn (fun i : Fin B.card => f i.val)
  have sd : d.SortedGE := by
    rw [List.sortedGE_iff_pairwise,List.pairwise_iff_getElem]
    intro i j hi hj hij
    simp only [d,List.getElem_ofFn]
    exact anti hij.le
  refine ⟨ofRowLens d sd,fun i => ?_⟩
  by_cases hi : i < B.card
  · rw [rowLen_ofRowLens (i := ⟨i,by simpa [d] using hi⟩)]
    simp [d]
  · have e : f i = 0 := by
      by_contra! hn
      exact hi (Shape.cell_bounds (⟨B,rfl⟩ : Shape B.card) (i := i) (j := 0)
        (mem_iff_lt_rowLen.mpr (lt_of_lt_of_le (Nat.pos_of_ne_zero hn) (bd i)))).1
    rw [e]
    by_contra! hn
    have hm : (i,0) ∈ ofRowLens d sd := mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hn)
    have he := (mem_ofRowLens.mp hm).choose
    exact hi (by simpa [d] using he)

variable {h : ℕ} (thin : Thin K B)

include thin in
theorem realize_first (P : Choices (active K B) (links K B) h) :
    ∃ R : YoungDiagram, Vertical K R ∧ Horizontal R B ∧ active K R = P.val := by
  let f := fun i => K.rowLen i + if i ∈ P.val then 1 else 0
  have bounds (i : ℕ) :
      K.rowLen i ≤ f i ∧ f i ≤ K.rowLen i + 1 ∧ f i ≤ B.rowLen i ∧ B.rowLen (i+1) ≤ f i := by
    have lo := contained.mp thin.1 i
    have hi := thin.2 i
    have a : i ∈ P.val → K.rowLen i < B.rowLen i := fun p => (active_iff _ _ i).mp (P.property.1 p)
    have b : K.rowLen i < B.rowLen (i+1) → i ∈ P.val :=
      fun p => P.property.2.1 ((links_iff _ _ i).mpr p)
    dsimp only [f]
    split
    · rename_i pos
      have := a pos
      omega
    · rename_i neg
      have := mt b neg
      omega
  have anti : Antitone f := antitone_nat_of_succ_le fun i =>
    (bounds (i+1)).2.2.1.trans (bounds i).2.2.2
  obtain ⟨R,e⟩ := realize f anti (fun i => (bounds i).2.2.1)
  refine ⟨R,vertical_iff.mpr ?_,horizontal_iff.mpr ?_,?_⟩
  · intro i; rw [e]; exact ⟨(bounds i).1,(bounds i).2.1⟩
  · intro i; rw [e]; exact (bounds i).2.2
  · ext i
    rw [active_iff,e]
    by_cases mem : i ∈ P.val <;> simp [mem,f]

include thin in
theorem realize_last (Q : Choices (active K B) ((links K B).image Nat.succ) h) :
    ∃ S : YoungDiagram, Horizontal K S ∧ Vertical S B ∧ active S B = Q.val := by
  let f := fun i => B.rowLen i - if i ∈ Q.val then 1 else 0
  have bounds (i : ℕ) :
      K.rowLen i ≤ f i ∧ f (i+1) ≤ K.rowLen i ∧ f i ≤ B.rowLen i ∧ B.rowLen i ≤ f i + 1 := by
    have lo := contained.mp thin.1 i
    have hi := thin.2 i
    have a : i ∈ Q.val → K.rowLen i < B.rowLen i := fun p => (active_iff _ _ i).mp (Q.property.1 p)
    have b : K.rowLen i < B.rowLen (i+1) → i+1 ∈ Q.val :=
      fun p => Q.property.2.1 (Finset.mem_image_of_mem _ ((links_iff _ _ i).mpr p))
    have left : K.rowLen i ≤ f i := by
      unfold f
      split
      · rename_i pos
        have := a pos
        omega
      · omega
    have right : f (i+1) ≤ K.rowLen i := by
      unfold f
      split
      · omega
      · rename_i neg
        have := mt b neg
        omega
    refine ⟨left,right,?_⟩
    unfold f
    split <;> omega
  have anti : Antitone f := antitone_nat_of_succ_le fun i =>
    (bounds i).2.1.trans (bounds i).1
  obtain ⟨S,e⟩ := realize f anti (fun i => (bounds i).2.2.1)
  refine ⟨S,horizontal_iff.mpr ?_,vertical_iff.mpr ?_,?_⟩
  · intro i; rw [e,e]; exact ⟨(bounds i).1,(bounds i).2.1⟩
  · intro i; rw [e]; exact (bounds i).2.2
  · ext i
    rw [active_iff,e]
    have a : i ∈ Q.val → K.rowLen i < B.rowLen i := fun p => (active_iff _ _ i).mp (Q.property.1 p)
    by_cases mem : i ∈ Q.val
    · have := a mem
      simp only [f,if_true,iff_true,mem]
      omega
    · simp [mem,f]

end Fourier.DiagramWindow.Ribbon
