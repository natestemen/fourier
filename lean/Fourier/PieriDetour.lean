import Fourier.GridNodes
import Fourier.GridResidue

/-!
# The missing-cell Pieri detour

The missing cell p lies outside the entire emitted prefix. It can be
adjoined to both endpoints of the intervening skew diagram. Each
spectator cell gives a diamond of the Young lattice. On that diamond
the singleton detour identity expresses the adjacent off-diagonal
entry as the ratio of the two positive branching weights. Multiplying
the ratios cancels the interior weights, independently of strip order.
-/

noncomputable section
namespace Fourier.Young.PieriDetour
open Contents Grid YoungDiagram
open scoped Classical

variable {κ L ν μ : YoungDiagram} {p d : Cell} {n : ℕ}

def content (c : Cell) : ℝ := ((c.2 : ℤ) - c.1 : ℤ)

def dimension (D : YoungDiagram) : ℕ :=
  Fintype.card (Tableau (⟨D,rfl⟩ : Shape D.card))

private theorem dim_shape (A : Shape n) : dimension A.val = Fintype.card (Tableau A) := by
  rcases A with ⟨D,hD⟩
  subst n
  rfl

/-- The positive branching amplitude, indexed by diagrams of arbitrary
sizes to allow products over a variable-length interval. -/
def alpha (A B : YoungDiagram) : ℝ :=
  Real.sqrt ((dimension B : ℝ) / (((A.card : ℝ) + 1) * dimension A))

theorem alpha_weight (A : Shape n) (B : Shape (n+1)) : alpha A.val B.val = weight A B := by
  rw [alpha, dim_shape A, dim_shape B, A.property]
  rfl

theorem alpha_pos (A B : YoungDiagram) : 0 < alpha A B := by
  have pos (D : YoungDiagram) : 0 < dimension D :=
    tableau_card_pos (⟨D, rfl⟩ : Shape D.card)
  have := pos A
  have := pos B
  unfold alpha
  positivity

structure Adds (A B : YoungDiagram) (c : Cell) : Prop where
  fresh : c ∉ A.cells
  cells : B.cells = insert c A.cells

theorem Adds.le (e : Adds κ L p) : κ ≤ L := by
  apply cells_subset_iff.mp
  rw [e.cells]
  exact Finset.subset_insert _ _

theorem Adds.mem (e : Adds κ L p) : p ∈ L.cells := by
  rw [e.cells]
  exact Finset.mem_insert_self _ _

theorem Adds.card (e : Adds κ L p) : L.card = κ.card + 1 := by
  change L.cells.card = κ.cells.card + 1
  rw [e.cells, Finset.card_insert_of_notMem e.fresh]

theorem edge_content {A : Shape n} {B : Shape (n+1)} (e : Adds A.val B.val p) :
    edge e.le = content p := by
  obtain ⟨T⟩ := tableau_nonempty A
  obtain ⟨i,hi⟩ := ((addLast e.le T).mem_iff p).mp e.mem
  cases i using Fin.lastCases with
  | last =>
    rw [← edge_eq e.le T, eigen, Tableau.content, hi]
    rfl
  | cast j =>
    rw [addLast_box] at hi
    exact (e.fresh ((T.mem_iff _).mpr ⟨j,hi⟩)).elim

theorem incomparable (e : Adds κ L p) (hp : p ∉ ν.cells)
    (hd : d ∈ ν.cells \ κ.cells) : ¬ p ≤ d ∧ ¬ d ≤ p := by
  obtain ⟨hd,hn⟩ := Finset.mem_sdiff.mp hd
  refine ⟨fun he => hp (ν.isLowerSet he hd), fun he => ?_⟩
  have hm : d ∈ L.cells := L.isLowerSet he e.mem
  rw [e.cells, Finset.mem_insert] at hm
  exact hm.elim (fun h => hp (h ▸ hd)) hn


/-- The update for one spectator. The sign is fixed by the positive
off-diagonal entry of the Young generator. -/
private theorem diamond_weight {A : Shape n} {B C : Shape (n+1)} {D : Shape (n+2)}
    (k : Adds A.val B.val d) (l : Adds A.val C.val p)
    (h : Adds B.val D.val p) (g : Adds C.val D.val d) :
    weight B D * Word.mix (content p - content d) = weight A C := by
  have ne : B ≠ C := by rintro rfl; exact h.fresh l.mem
  obtain ⟨P⟩ := tableau_nonempty A
  have he := Grid.detour h.le g.le ne ⟨A,k.le⟩ l.le
  rw [Grid.old_eq _ _ _ _ P, Grid.off_diagonal _ _ _ _ ne P] at he
  change weight B D / weight A C *
    (if edge k.le = edge g.le ∧ edge h.le = edge l.le then Word.mix (edge g.le - edge l.le)
    else 0) = 1 at he
  rw [edge_content k, edge_content g, edge_content h, edge_content l, if_pos ⟨rfl,rfl⟩,
    ← neg_sub (content p) (content d), Word.mix_neg, div_mul_eq_mul_div] at he
  exact (div_eq_one_iff_eq (weight_pos A C).ne').mp he

theorem diamond (k : Adds κ ν d) (l : Adds κ L p) (h : Adds ν μ p) (g : Adds L μ d) :
    alpha ν μ * Word.mix (content p - content d) = alpha κ L := by
  let A : Shape κ.card := ⟨κ,rfl⟩
  let B : Shape (κ.card+1) := ⟨ν,k.card⟩
  let C : Shape (κ.card+1) := ⟨L,l.card⟩
  let D : Shape (κ.card+2) := ⟨μ,by rw [h.card, k.card]⟩
  have he := diamond_weight (A := A) (B := B) (C := C) (D := D) k l h g
  rw [← alpha_weight, ← alpha_weight] at he
  exact he

/-- Pick the next spectator by minimality in the skew diagram. -/
private theorem first (incl : κ ≤ ν) (hne : κ ≠ ν) :
    ∃ (d : Cell) (B : YoungDiagram), d ∈ ν.cells \ κ.cells ∧ Adds κ B d ∧ B ≤ ν := by
  have hs : (ν.cells \ κ.cells).Nonempty := by
    rw [Finset.nonempty_iff_ne_empty, Ne, Finset.sdiff_eq_empty_iff_subset]
    exact fun h => hne (le_antisymm incl (cells_subset_iff.mp h))
  obtain ⟨d,hd⟩ := Finset.exists_minimal hs
  obtain ⟨hν,hκ⟩ := Finset.mem_sdiff.mp hd.1
  have lower : IsLowerSet ((insert d κ.cells : Finset Cell) : Set Cell) := by
    intro y x hxy hy
    rw [Finset.mem_coe, Finset.mem_insert] at hy ⊢
    rcases hy with rfl | hy
    · by_cases hx : x ∈ κ.cells
      · exact Or.inr hx
      exact Or.inl (le_antisymm hxy (hd.le_of_le
        (Finset.mem_sdiff.mpr ⟨ν.isLowerSet hxy hν,hx⟩) hxy))
    · exact Or.inr (κ.isLowerSet hxy hy)
  exact ⟨d, ⟨insert d κ.cells,lower⟩, hd.1, ⟨hκ,rfl⟩,
    cells_subset_iff.mp (Finset.insert_subset hν (cells_subset_iff.mpr incl))⟩

/-- The new diagram still admits p. The two insertions commute. -/
private theorem extend (l : Adds κ L p) (k : Adds κ ν d) (hn : p ∉ ν.cells) :
    Adds ν (ν ⊔ L) p ∧ Adds L (ν ⊔ L) d := by
  have he : (ν ⊔ L).cells = insert p ν.cells := by
    rw [cells_sup, l.cells, Finset.union_insert, Finset.union_eq_left.mpr
      (cells_subset_iff.mpr k.le)]
  have hd : d ≠ p := fun h => hn (h ▸ k.mem)
  refine ⟨⟨hn,he⟩,⟨?_,?_⟩⟩
  · simp [l.cells, k.fresh, hd]
  · rw [he, k.cells, l.cells, Finset.insert_comm]

/-- The product of all actual off-diagonal factors in the skew interval. -/
def exchanges (κ ν : YoungDiagram) (p : Cell) : ℝ :=
  ∏ d ∈ ν.cells \ κ.cells, Word.mix (content p - content d)

/-- Unnormalized cancellation over the entire skew diagram. No assumption
about a chosen standard order or about a strip character is needed. -/
theorem telescope {κ L : YoungDiagram} (incl : κ ≤ ν) (l : Adds κ L p) (h : Adds ν μ p) :
    alpha ν μ * exchanges κ ν p = alpha κ L := by
  by_cases he : κ = ν
  · subst κ
    have hm : μ = L := YoungDiagram.ext (h.cells.trans l.cells.symm)
    simp [exchanges,hm]
  obtain ⟨d,B,hd,k,sub⟩ := first incl he
  have hp : p ∉ B.cells := fun hB => h.fresh (sub hB)
  obtain ⟨hB,gB⟩ := extend l k hp
  have lower := telescope sub hB h
  have decomp : exchanges κ ν p = exchanges B ν p * Word.mix (content p - content d) := by
    unfold exchanges
    rw [k.cells, Finset.sdiff_insert, Finset.prod_erase_mul _ _ hd]
  rw [decomp, ← mul_assoc, lower, diamond k l hB gB]
termination_by (ν.cells \ κ.cells).card
decreasing_by
  rw [k.cells, Finset.sdiff_insert]
  exact Finset.card_lt_card (Finset.erase_ssubset hd)

/-- The Pieri detour coefficient, with its true dimension normalization. -/
theorem cancellation (incl : κ ≤ ν) (l : Adds κ L p) (h : Adds ν μ p) :
    alpha ν μ * (alpha κ L)⁻¹ * exchanges κ ν p = 1 := by
  rw [mul_right_comm, telescope incl l h, mul_inv_cancel₀ (alpha_pos κ L).ne']


/-- Explicit row-residue times reciprocal-derivative formula, in the
one-box Cauchy normalizations from the grid. -/
theorem residue_cancellation {m : ℕ} {A : Shape n} {B : Shape (n+1)}
    {C : Shape (m+1)} {D : Shape (m+2)} (incl : A.val ≤ C.val)
    (l : Adds A.val B.val p) (h : Adds C.val D.val p) :
    Real.sqrt (Cauchy.rowResidue (upX C) (downY C) ⟨D,h.le⟩) *
      Real.sqrt (Cauchy.colResidue (upX B) (downY B) ⟨A,l.le⟩) *
      exchanges A.val C.val p = 1 := by
  have ha : weight C D = Real.sqrt (Cauchy.rowResidue (upX C) (downY C) ⟨D,h.le⟩) :=
    (cell_normalizations C (upX_injective C) (xy_ne C)).1 ⟨D,h.le⟩
  have hb : (weight A B)⁻¹ = Real.sqrt (Cauchy.colResidue (upX B) (downY B) ⟨A,l.le⟩) :=
    (cell_normalizations B (upX_injective B) (xy_ne B)).2 ⟨A,l.le⟩
  rw [← ha, ← hb, ← alpha_weight, ← alpha_weight]
  exact cancellation incl l h

/-! ## The actual long cycle

The unique-term argument is proved on the tableau matrices. At a fixed
position i of the missing cell, all other boxes must keep their order.
Peeling off the last adjacent swap gives an off-diagonal diamond at each
step until the original position is reached. -/

variable {A : Shape n} {B : Shape (n+1)}

/-- Removing the letter at i from U gives T, with no reordering. -/
def Aligned (i : Fin (n+1)) (U : Tableau B) (T : Tableau A) : Prop :=
  ∀ j, U.box (i.succAbove j) = T.box j

private theorem last_adds (e : A.val ≤ B.val) (T : Tableau A) :
    Adds A.val B.val ((addLast e T).box (Fin.last n)) := by
  have fresh : (addLast e T).box (Fin.last n) ∉ A.val.cells := by
    intro hh
    obtain ⟨i,hi⟩ := (T.mem_iff _).mp hh
    exact i.castSucc_ne_last ((addLast e T).box_injective ((addLast_box e T i).trans hi))
  refine ⟨fresh, ?_⟩
  apply (Finset.eq_of_subset_of_card_le
    (Finset.insert_subset ((addLast e T).val (Fin.last n)).property
      (cells_subset_iff.mpr e)) ?_).symm
  change B.val.cells.card ≤ (insert ((addLast e T).box (Fin.last n)) A.val.cells).card
  rw [Finset.card_insert_of_notMem fresh]
  exact le_of_eq (B.property.trans (congrArg Nat.succ A.property.symm))

private theorem aligned_last (e : A.val ≤ B.val) (U : Tableau B) (T : Tableau A) :
    Aligned (Fin.last n) U T ↔ U = addLast e T := by
  constructor
  · exact fun ha => Tableau.ext_prefix (fun i => by
      simpa [addLast_box] using ha i)
  · rintro rfl
    intro j
    rw [Fin.succAbove_last_apply, addLast_box]

private theorem prefix_cast {C : Shape (n+1)} (k : A.val ≤ C.val) (T : Tableau A)
    (i : Fin (n+1)) :
    (addLast k T).initial i.castSucc.val = T.initial i.val := by
  ext c
  constructor
  · rintro ⟨j,hj,he⟩
    cases j using Fin.lastCases with
    | last => simp [Fin.val_last] at hj; omega
    | cast j => exact ⟨j,hj, (addLast_box k T j).symm.trans he⟩
  · rintro ⟨j,hj,he⟩
    exact ⟨j.castSucc,hj,(addLast_box k T j).trans he⟩

section Peel

variable {C : Shape (n+1)} {D : Shape (n+2)}
    (k : A.val ≤ B.val) (g : C.val ≤ D.val) (T : Tableau A)
    (U : Tableau C) (i : Fin (n+1))

private theorem aligned_cast (h : Aligned i.castSucc (addLast g U) (addLast k T)) :
    Aligned i U T := by
  intro j
  have e := h j.castSucc
  rw [Fin.castSucc_succAbove_castSucc, addLast_box, addLast_box] at e
  exact e

private theorem aligned_incl (h : Aligned i U T) : A.val ≤ C.val := by
  intro c hc
  obtain ⟨j,rfl⟩ := (T.mem_iff c).mp hc
  exact (U.mem_iff _).mpr ⟨_, h j⟩

private theorem aligned_extend (l : A.val ≤ C.val) (e : Adds B.val D.val p)
    (hp : U.box i = p) (h : Aligned i U T) :
    Aligned i.castSucc (addLast g U) (addLast k T) := by
  intro j
  cases j using Fin.lastCases with
  | cast j =>
    rw [Fin.castSucc_succAbove_castSucc, addLast_box, addLast_box]
    exact h j
  | last =>
    rw [Fin.succAbove_of_le_castSucc _ _ (Fin.castSucc_le_castSucc_iff.mpr i.le_last)]
    have a := last_adds k T
    have z := last_adds g U
    have hm : (addLast g U).box (Fin.last (n+1)) ∈ B.val.cells := by
      have hz := z.mem
      rw [e.cells, Finset.mem_insert] at hz
      exact hz.resolve_left fun he =>
        z.fresh ((U.mem_iff _).mpr ⟨i,hp.trans he.symm⟩)
    rw [a.cells, Finset.mem_insert] at hm
    exact hm.resolve_right fun he => z.fresh (l he)

end Peel


private theorem stop (T : Tableau A) (U : Tableau B)
    (init : T.initial (Fin.last n).val = (κ : Set Cell))
    (l : Adds κ L p) (e : Adds A.val B.val p) :
    oneBox e.le U (Fin.last n) T =
      if Aligned (Fin.last n) U T then (alpha κ L : ℂ) else 0 := by
  rw [Fin.val_last, T.initial_full] at init
  have eq : A.val = κ := YoungDiagram.ext (Finset.coe_injective init)
  have eq' : B.val = L := YoungDiagram.ext (by rw [e.cells,l.cells,eq])
  rw [Grid.match_entry, ← eq, ← eq', alpha_weight]
  simp only [aligned_last e.le]

/-- The actual induction matrix has only the order-preserving detour in
the sector where the missing cell occurs at i. Its surviving amplitude
is the single weight at the base of the chain. -/
theorem oneBox_detour (T : Tableau A) (U : Tableau B) (i : Fin (n+1))
    (init : T.initial i.val = (κ : Set Cell)) (l : Adds κ L p)
    (e : Adds A.val B.val p) (pos : U.box i = p) :
    oneBox e.le U i T = if Aligned i U T then (alpha κ L : ℂ) else 0 := by
  induction n with
  | zero =>
    have hi : i = Fin.last 0 := by apply Fin.ext; rw [Fin.val_last]; omega
    subst i
    exact stop T U init l e
  | succ n ih =>
    cases i using Fin.lastCases with
    | last => exact stop T U init l e
    | cast i =>
      obtain ⟨⟨D,P,k⟩,rfl⟩ := (branchEquiv A).surjective T
      obtain ⟨⟨C,Q,g⟩,rfl⟩ := (branchEquiv B).surjective U
      change (addLast g Q).box i.castSucc = p at pos
      rw [addLast_box] at pos
      change (addLast k P).initial i.castSucc.val = _ at init
      rw [prefix_cast] at init
      change oneBox e.le (addLast g Q) i.castSucc (addLast k P) =
        if Aligned i.castSucc (addLast g Q) (addLast k P) then _ else _
      by_cases sub : D.val ≤ C.val
      · have hp : p ∈ C.val.cells := (Q.mem_iff _).mpr ⟨i,pos⟩
        have ne : A ≠ C := by rintro rfl; exact e.fresh hp
        have ec : Adds D.val C.val p := by
          have hn : p ∉ D.val.cells := fun h => e.fresh (k h)
          refine ⟨hn, (Finset.eq_of_subset_of_card_le
            (Finset.insert_subset hp (cells_subset_iff.mpr sub)) ?_).symm⟩
          rw [Finset.card_insert_of_notMem hn]
          exact le_of_eq (C.property.trans (congrArg Nat.succ D.property.symm))
        have hf := Grid.detour e.le g ne ⟨D,k⟩ sub
        rw [Grid.old_eq e.le g ⟨D,k⟩ sub P] at hf
        have ha : Aligned i.castSucc (addLast g Q) (addLast k P) ↔ Aligned i Q P :=
          ⟨aligned_cast k g P Q i, aligned_extend k g P Q i sub e pos⟩
        rw [Grid.old_entry k e.le sub g, hf, Complex.ofReal_one, one_mul, ih P Q i init ec pos]
        simp only [ha]
      · have hn : ¬ Aligned i.castSucc (addLast g Q) (addLast k P) :=
          fun ha => sub (aligned_incl P Q i (aligned_cast k g P Q i ha))
        rw [Grid.no_path k e.le g sub, if_neg hn]


/-- The inverse cycle sends i to the last position, as in the Pieri
representative. On the missing-cell sector its normalized matrix has
only the order-preserving entry. -/
theorem normalized_cycle (T : Tableau A) (U : Tableau B) (i : Fin (n+1))
    (init : T.initial i.val = (κ : Set Cell)) (l : Adds κ L p)
    (e : Adds A.val B.val p) (pos : U.box i = p) :
    alpha A.val B.val * (alpha κ L)⁻¹ *
        (representation (n+1)).rep B (cycle i)⁻¹ (addLast e.le T) U =
      if Aligned i U T then 1 else 0 := by
  have hh := oneBox_detour T U i init l e pos
  rw [oneBox] at hh
  rw [(representation _).inv, Matrix.transpose_apply, mul_right_comm, alpha_weight]
  by_cases ha : Aligned i U T
  · rw [if_pos ha] at hh ⊢
    rw [Complex.ofReal_injective hh, mul_inv_cancel₀ (alpha_pos κ L).ne']
  · rw [if_neg ha] at hh ⊢
    have hz := Complex.ofReal_eq_zero.mp hh
    rw [hz, zero_mul]

theorem cycle_entry (T : Tableau A) (U : Tableau B) (i : Fin (n+1))
    (init : T.initial i.val = (κ : Set Cell)) (l : Adds κ L p)
    (e : Adds A.val B.val p) (pos : U.box i = p) :
    (representation (n+1)).rep B (cycle i)⁻¹ (addLast e.le T) U =
      if Aligned i U T then exchanges κ A.val p else 0 := by
  have incl : κ ≤ A.val := by
    intro c hc
    have hm : c ∈ T.initial i.val := by rw [init]; exact hc
    obtain ⟨j,_,hj⟩ := hm
    exact (T.mem_iff _).mpr ⟨j,hj⟩
  have hn : alpha A.val B.val * (alpha κ L)⁻¹ ≠ 0 :=
    mul_ne_zero (alpha_pos _ _).ne' (inv_ne_zero (alpha_pos _ _).ne')
  apply mul_left_cancel₀ hn
  rw [normalized_cycle T U i init l e pos]
  split
  · exact (cancellation incl l e).symm
  · simp

private theorem cycle_position (i : Fin (n+1)) (j : Fin n) :
    cycle i j.castSucc = i.succAbove j := by
  rw [cycle_cast]
  split
  · rename_i h
    exact (Fin.succAbove_of_castSucc_lt _ _ h).symm
  · rename_i h
    exact (Fin.succAbove_of_le_castSucc _ _ (le_of_not_gt h)).symm

private theorem last_box (T : Tableau A) (e : Adds A.val B.val p) :
    (addLast e.le T).box (Fin.last n) = p := by
  have h := (last_adds e.le T).mem
  rw [e.cells, Finset.mem_insert] at h
  exact h.resolve_right (last_adds e.le T).fresh

/-- The unique order-preserving filling exists. Move p left across the
suffix by the cycle. Incomparability guarantees standardness. -/
def move (T : Tableau A) (i : Fin (n+1)) (init : T.initial i.val = (κ : Set Cell))
    (l : Adds κ L p) (e : Adds A.val B.val p) : Tableau B := by
  refine ⟨(cycle i).symm.trans (addLast e.le T).val, ?_⟩
  intro a b
  obtain ⟨r,rfl⟩ := (cycle i).surjective a
  obtain ⟨s,rfl⟩ := (cycle i).surjective b
  simp only [Equiv.trans_apply, Equiv.symm_apply_apply]
  change (addLast e.le T).box r < (addLast e.le T).box s → _
  cases r using Fin.lastCases <;> cases s using Fin.lastCases
  · exact fun h => (lt_irrefl _ h).elim
  · rename_i j
    rw [last_box T e, addLast_box]
    intro h
    exact (e.fresh (A.val.isLowerSet h.le (T.val j).property)).elim
  · rename_i j
    rw [addLast_box, last_box T e, cycle_last, cycle_cast]
    intro h
    have hm : T.box j ∈ L.cells := L.isLowerSet h.le l.mem
    rw [l.cells, Finset.mem_insert] at hm
    have hh : T.box j ∈ T.initial i.val := by rw [init]; exact hm.resolve_left h.ne
    obtain ⟨a,ha,he⟩ := hh
    have hj : j.val < i.val := T.box_injective he ▸ ha
    rw [if_pos hj]
    exact hj
  · rename_i a b
    rw [addLast_box, addLast_box, cycle_position, cycle_position]
    exact fun h => Fin.strictMono_succAbove i (T.property a b h)

theorem move_pos (T : Tableau A) (i : Fin (n+1)) (init : T.initial i.val = (κ : Set Cell))
    (l : Adds κ L p) (e : Adds A.val B.val p) :
    (move T i init l e).box i = p := by
  change (addLast e.le T).box ((cycle i).symm i) = p
  rw [show (cycle i).symm i = Fin.last n from (cycle i).symm_apply_eq.mpr (cycle_last i).symm,
    last_box T e]

theorem move_aligned (T : Tableau A) (i : Fin (n+1)) (init : T.initial i.val = (κ : Set Cell))
    (l : Adds κ L p) (e : Adds A.val B.val p) :
    Aligned i (move T i init l e) T := by
  intro j
  change (addLast e.le T).box ((cycle i).symm (i.succAbove j)) = _
  rw [← cycle_position, Equiv.symm_apply_apply, addLast_box]


/-- Any possible outgoing diagram must have p as the last emitted
cell. This uses only the rank and containment of the two inputs. -/
theorem forced_last (l : Adds κ L p) (e : A.val ≤ B.val)
    (hL : L ≤ B.val) (missing : ¬ L ≤ A.val) (incl : κ ≤ A.val) :
    Adds A.val B.val p := by
  have hn : p ∉ A.val.cells := by
    intro h
    apply missing
    apply cells_subset_iff.mp
    rw [l.cells]
    exact Finset.insert_subset h (cells_subset_iff.mpr incl)
  refine ⟨hn, (Finset.eq_of_subset_of_card_le
    (Finset.insert_subset (show p ∈ B.val.cells from hL l.mem) (cells_subset_iff.mpr e)) ?_).symm⟩
  rw [Finset.card_insert_of_notMem hn]
  exact le_of_eq (B.property.trans (congrArg Nat.succ A.property.symm))

/-- For fixed T, exactly one missing-cell input filling has a nonzero
matrix element. This excludes interference from any other ordering. -/
theorem unique_filling (T : Tableau A) (i : Fin (n+1))
    (init : T.initial i.val = (κ : Set Cell)) (l : Adds κ L p) (e : Adds A.val B.val p) :
    ∃! U : Tableau B, U.box i = p ∧
      (representation (n+1)).rep B (cycle i)⁻¹ (addLast e.le T) U ≠ 0 := by
  let M := move T i init l e
  have pos : M.box i = p := move_pos T i init l e
  have good : Aligned i M T := move_aligned T i init l e
  refine ⟨M, ⟨pos, ?_⟩, ?_⟩
  · intro bad
    have h := normalized_cycle T M i init l e pos
    rw [if_pos good, bad, mul_zero] at h
    exact zero_ne_one h
  · rintro U ⟨hp, hu⟩
    have ha : Aligned i U T := by
      by_contra hn
      rw [cycle_entry T U i init l e hp, if_neg hn] at hu
      exact hu rfl
    apply Tableau.ext
    intro j
    by_cases hj : j = i
    · subst j
      exact hp.trans pos.symm
    · obtain ⟨r,rfl⟩ := Fin.exists_succAbove_eq hj
      exact (ha r).trans (good r).symm

abbrev Sector (A : Shape n) (κ : YoungDiagram) (i : Fin (n+1)) :=
  {T : Tableau A // T.initial i.val = (κ : Set Cell)}

/-- The normalized matrix of the actual long cycle is identity between
the two ordered path sectors. The row index puts p last, the column
index puts p at the beginning of the suffix. -/
def block (i : Fin (n+1)) (l : Adds κ L p) (e : Adds A.val B.val p) :
    Matrix (Sector A κ i) (Sector A κ i) ℝ :=
  Matrix.of fun T U => alpha A.val B.val * (alpha κ L)⁻¹ *
    (representation (n+1)).rep B (cycle i)⁻¹ (addLast e.le T.val) (move U.val i U.property l e)

theorem block_eq_one (i : Fin (n+1)) (l : Adds κ L p) (e : Adds A.val B.val p) :
    block i l e = 1 := by
  ext T U
  have ha : Aligned i (move U.val i U.property l e) T.val ↔ T = U := by
    constructor
    · intro ha
      apply Subtype.ext
      apply Tableau.ext
      intro j
      exact (ha j).symm.trans (move_aligned U.val i U.property l e j)
    · rintro rfl
      exact move_aligned _ _ _ _ _
  rw [block, Matrix.of_apply, normalized_cycle T.val _ i T.property l e
    (move_pos U.val i U.property l e), Matrix.one_apply]
  simp only [ha]

/-- This includes both signed strip vectors, with no dependence on which
character they carry. No off-diagonal path sum is assumed. -/
theorem normalized_overlap (i : Fin (n+1)) (l : Adds κ L p) (e : Adds A.val B.val p)
    (v : Sector A κ i → ℝ) (norm : ∑ T, v T ^ 2 = 1) :
    (∑ T, ∑ U, v T * block i l e T U * v U) = 1 := by
  rw [block_eq_one]
  simpa [Matrix.one_apply, mul_ite, ite_mul, sq] using norm




/-! ## Ratios of the global signed-transform normalization -/

/-- The binomial and tableau-dimension prefactor for the whole strip. -/
def normalization (A B : YoungDiagram) : ℝ :=
  Real.sqrt ((dimension B : ℝ) / ((B.card.choose A.card : ℝ) * dimension A))

theorem normalization_pos (incl : κ ≤ ν) : 0 < normalization κ ν := by
  have hk : 0 < dimension κ := tableau_card_pos (⟨κ,rfl⟩ : Shape κ.card)
  have hn : 0 < dimension ν := tableau_card_pos (⟨ν,rfl⟩ : Shape ν.card)
  have hc := Nat.choose_pos (show κ.card ≤ ν.card from Finset.card_le_card incl)
  unfold normalization
  positivity

/-- Adding an old letter to the lower shape and an output letter to
the upper shape leaves the strip length unchanged. They may be different
cells, so this applies to active crossings as well as detours. -/
theorem old_ratio (incl : κ ≤ ν) (l : Adds κ L p) (h : Adds ν μ d) :
    normalization L μ / normalization κ ν = alpha ν μ * (alpha κ L)⁻¹ := by
  have hk : 0 < dimension κ := tableau_card_pos (⟨κ,rfl⟩ : Shape κ.card)
  have hn : 0 < dimension ν := tableau_card_pos (⟨ν,rfl⟩ : Shape ν.card)
  have hl : 0 < dimension L := tableau_card_pos (⟨L,rfl⟩ : Shape L.card)
  have hle : κ.card ≤ ν.card := Finset.card_le_card incl
  have hc₁ := Nat.choose_pos hle
  have hc₂ := Nat.choose_pos (Nat.succ_le_succ hle)
  have hr : ((ν.card : ℝ) + 1) * ν.card.choose κ.card =
      (((ν.card+1).choose (κ.card+1) : ℕ) : ℝ) * ((κ.card : ℝ) + 1) := by
    exact_mod_cast Nat.add_one_mul_choose_eq ν.card κ.card
  rw [← div_eq_mul_inv, normalization, normalization, alpha, alpha, h.card, l.card,
    ← Real.sqrt_div (by positivity), ← Real.sqrt_div (by positivity)]
  congr 1
  field_simp
  linear_combination (dimension μ : ℝ) * hr

/-- A star increases the strip length by one. The square-root factor
is the reciprocal normalization of the new star position. -/
theorem star_ratio (incl : κ ≤ ν) (h : Adds ν μ d) :
    normalization κ μ / normalization κ ν =
      Real.sqrt ((ν.card + 1 - κ.card : ℕ) : ℝ) * alpha ν μ := by
  have hk : 0 < dimension κ := tableau_card_pos (⟨κ,rfl⟩ : Shape κ.card)
  have hn : 0 < dimension ν := tableau_card_pos (⟨ν,rfl⟩ : Shape ν.card)
  have hle : κ.card ≤ ν.card := Finset.card_le_card incl
  have hc₁ := Nat.choose_pos hle
  have hc₂ := Nat.choose_pos (Nat.le_succ_of_le hle)
  have hr : (ν.card.choose κ.card : ℝ) * ((ν.card : ℝ) + 1) =
      (((ν.card+1).choose κ.card : ℕ) : ℝ) * ((ν.card + 1 - κ.card : ℕ) : ℝ) := by
    exact_mod_cast Nat.choose_mul_succ_eq ν.card κ.card
  rw [normalization, normalization, alpha, h.card, ← Real.sqrt_div (by positivity),
    ← Real.sqrt_mul (by positivity)]
  congr 1
  field_simp
  linear_combination (dimension μ : ℝ) * hr

theorem normalized_detour (incl : κ ≤ ν) (l : Adds κ L p) (h : Adds ν μ p) :
    normalization L μ / normalization κ ν * exchanges κ ν p = 1 := by
  rw [old_ratio incl l h, cancellation incl l h]

end Fourier.Young.PieriDetour
