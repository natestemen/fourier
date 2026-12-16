import Fourier.MovingBoundary
import Fourier.PhaseSweep

/-!
# Physical phase coordinates on a transposed Young window

Start with the horizontal lists after transposition. Negating the
retained contents yields the physical vertical coordinates, and the
star stays last. Both phase thresholds count actual cells, with their
multiplicities, in the emitted diagram minus the old diagram.
-/

noncomputable section
namespace Fourier.Boundary.Nodes

open VerticalPhase Equiv Exterior
open scoped Classical

variable {n h : ℕ} (b : Nodes n)

/-- Signed multiplicities are implemented by subtracting the two
diagram sums. Repeated contents in different rows remain separate. -/
def mass (f : ℤ → ℤ) (D : YoungDiagram) : ℤ :=
  ∑ c ∈ D.cells, f ((c.2 : ℤ) - c.1)

theorem transpose_mass (f : ℤ → ℤ) (D : YoungDiagram) :
    mass f D.transpose = ∑ c ∈ D.cells, f ((c.1 : ℤ) - c.2) := by
  simp [mass, YoungDiagram.transpose, Equiv.finsetCongr_apply, Finset.sum_map]

/-- Signed counts of physical contents in S minus those in R. -/
def counts (R S : YoungDiagram) : Counts where
  gt x := mass (fun y => flag (x < y)) S - mass (fun y => flag (x < y)) R
  ge x := mass (fun y => flag (x ≤ y)) S - mass (fun y => flag (x ≤ y)) R

def verticalCol (a : b.Label) : Option ℤ :=
  Fin.cases none (fun i => some (-b.y i)) (OrderDual.ofDual a).val

theorem verticalCol_neg (a : b.Label) :
    b.table.p a = (b.verticalCol a).map (fun y => -(y : ℝ)) := by
  change b.rawCol (OrderDual.ofDual a).val = _
  unfold rawCol verticalCol
  generalize (OrderDual.ofDual a).val = r
  cases r using Fin.cases <;> simp

theorem verticalCol_order (a c : b.Label) :
    a < c ↔ b.verticalCol c < b.verticalCol a := by
  change (OrderDual.ofDual c).val < (OrderDual.ofDual a).val ↔ _
  unfold verticalCol
  generalize (OrderDual.ofDual a).val = i
  generalize (OrderDual.ofDual c).val = j
  cases i using Fin.cases <;> cases j using Fin.cases <;> simp [b.yd.lt_iff_gt]

/-- The positive residue normalization changes neither the order nor
the physical labels. -/
def physical (B : Counts) : b.table.normalized.Physical where
  B := B
  q a := -b.interlaced.z a
  p := b.verticalCol
  rows a := by
    change b.table.q a = _
    rw [b.interlaced.output, Int.cast_neg, neg_neg]
  cols := b.verticalCol_neg
  orderQ := by
    intro a c h
    change -b.x (OrderDual.ofDual c).val < -b.x (OrderDual.ofDual a).val
    exact neg_lt_neg (b.xd (show (OrderDual.ofDual c).val < (OrderDual.ofDual a).val from h))
  orderP := b.verticalCol_order

@[simp] theorem verticalCol_star : b.verticalCol b.interlaced.star = none := rfl

/-- A vertical window for the physical endpoints R and S. -/
def vertical {R S : YoungDiagram} (c : DiagramWindow.Compatible R.transpose S.transpose) :
    (DiagramWindow.nodes c).table.normalized.Physical :=
  (DiagramWindow.nodes c).physical (counts R S)


namespace Window
open DiagramWindow

variable {b : Nodes n} (w : b.Window h)

theorem emitted_mass (ok : w.Chronology) (pad : Padded b) (j : Fin h) (f : ℤ → ℤ) :
    mass f (w.emittedShape ok (j.val+1)).transpose -
      mass f (w.emittedShape ok j.val).transpose = f (-w.q j) := by
  obtain ⟨r,hr⟩ := (b.mem_X _).mp (Finset.mem_sdiff.mp (w.output j)).1
  have fresh : (r.val, (w.emitted j.val r).toNat) ∉ (w.emittedShape ok j.val).cells := by
    rw [YoungDiagram.mem_cells, YoungDiagram.mem_iff_lt_rowLen]
    have he := w.emitted_len ok pad j.val r
    omega
  rw [transpose_mass, transpose_mass, w.emitted_insert ok pad j r hr.symm,
    Finset.sum_insert fresh, add_sub_cancel_right]
  congr 1
  rw [Int.toNat_of_nonneg (w.emitted_nonneg ok pad _ _), emitted,
    w.selected_x j r hr.symm j, if_neg (lt_irrefl _)]
  ring

theorem old_mass (ok : w.Chronology) (pad : Padded b) (j : Fin h) (f : ℤ → ℤ) :
    mass f (w.oldShape ok (j.val+1)).transpose -
      mass f (w.oldShape ok j.val).transpose = (w.p j).elim 0 (fun y => f (-y)) := by
  cases hp : w.p j with
  | none => rw [w.star_unchanged ok j hp, sub_self]; rfl
  | some y =>
    obtain ⟨i,rfl⟩ := (b.mem_Y _).mp (Finset.mem_sdiff.mp (w.input j y hp)).1
    have fresh : (i.val, (w.old j.val i).toNat) ∉ (w.oldShape ok j.val).cells := by
      rw [YoungDiagram.mem_cells, YoungDiagram.mem_iff_lt_rowLen]
      have he := w.old_len ok pad j.val i
      omega
    rw [transpose_mass, transpose_mass, w.old_insert ok pad j i hp, Finset.sum_insert fresh,
      add_sub_cancel_right]
    change f _ = f (-b.y i)
    congr 1
    rw [Int.toNat_of_nonneg (w.old_nonneg ok pad _ _), Window.old, Y,
      if_pos ((w.remaining_selected hp _).mpr le_rfl)]
    ring

private theorem prefix_mass (F : ℕ → ℤ) (j : Fin h) :
    (∑ i ∈ Finset.Iio j, (F (i.val+1) - F i.val)) = F j.val - F 0 := by
  rw [← Finset.sum_range_sub]
  refine Finset.sum_bij (fun i _ => i.val) (fun i hi =>
    Finset.mem_range.mpr (show i < j from Finset.mem_Iio.mp hi)) (fun _ _ _ _ => Fin.ext) ?_ (fun _ _ => rfl)
  intro k hk
  have hl := Finset.mem_range.mp hk
  exact ⟨⟨k,hl.trans j.isLt⟩, Finset.mem_Iio.mpr hl, rfl⟩

private theorem suffix_mass (F : ℕ → ℤ) (j : Fin h) :
    (∑ i ∈ Finset.Ioi j, (F (i.val+1) - F i.val)) = F h - F (j.val+1) := by
  rw [← Finset.sum_Ico_sub F j.isLt]
  refine Finset.sum_bij (fun i _ => i.val) (fun i hi =>
    Finset.mem_Ico.mpr ⟨Finset.mem_Ioi.mp hi, i.isLt⟩)
    (fun _ _ _ _ => Fin.ext) ?_ (fun _ _ => rfl)
  intro k hk
  obtain ⟨hl,ht⟩ := Finset.mem_Ico.mp hk
  exact ⟨⟨k,ht⟩, Finset.mem_Ioi.mpr hl, rfl⟩


variable {R S : YoungDiagram} (c : Compatible R.transpose S.transpose)
  (v : (nodes c).Window h) (ok : v.Chronology)

/-- At each local gate the earlier outputs and later finite inputs
convert the endpoint difference into the difference of the actual
mixed pair. This works for every content statistic. -/
theorem mass_cut (f : ℤ → ℤ) (j : Fin h) :
    mass f S - mass f R + (∑ i ∈ Finset.Iio j, f (-v.q i)) +
      (∑ i ∈ Finset.Ioi j, (v.p i).elim 0 (fun y => f (-y))) =
    mass f (v.emittedShape ok j.val).transpose -
      mass f (v.oldShape ok (j.val+1)).transpose := by
  have a := prefix_mass (fun t => mass f (v.emittedShape ok t).transpose) j
  have b' := suffix_mass (fun t => mass f (v.oldShape ok t).transpose) j
  simp only [v.emitted_mass ok (diagram_padded c), emitted_initial c v ok,
    YoungDiagram.transpose_transpose] at a
  simp only [v.old_mass ok (diagram_padded c), old_final c v ok,
    YoungDiagram.transpose_transpose] at b'
  rw [a,b']
  ring

theorem current_counts (j : Fin h) :
    current (counts R S) (fun i => -v.q i) (fun i => (v.p i).map Neg.neg) j =
      counts (v.oldShape ok (j.val+1)).transpose (v.emittedShape ok j.val).transpose := by
  unfold current counts
  congr 1
  · funext x
    have flag_eq (p : Option ℤ) :
        flag (some x < p.map Neg.neg) = p.elim 0 (fun y => flag (x < -y)) := by
      cases p <;> simp [flag]
    simpa only [flag_eq] using (mass_cut c v ok (fun y => flag (x < y)) j)
  · funext x
    have flag_eq (p : Option ℤ) :
        flag (some x ≤ p.map Neg.neg) = p.elim 0 (fun y => flag (x ≤ -y)) := by
      cases p <;> simp [flag]
    simpa only [flag_eq] using (mass_cut c v ok (fun y => flag (x ≤ y)) j)


variable (Q : (nodes c).table.normalized.Out h) (τ : Perm (Fin h))
  (P : (nodes c).table.normalized.In h) (σ : Perm (Fin h))

theorem selected_vertical_p (j : Fin h) :
    (vertical c).p (reorder P.val σ j) = ((selected Q τ P σ).p j).map Neg.neg := by
  change (nodes c).verticalCol (reorder P.val σ j) =
    (Fin.cases none (fun i => some ((nodes c).y i))
      (OrderDual.ofDual (reorder P.val σ j)).val : Option ℤ).map Neg.neg
  unfold verticalCol
  generalize (OrderDual.ofDual (reorder P.val σ j)).val = i
  cases i using Fin.cases <;> rfl

/-- On actual normalized input and output orders, the causal phase
network reads exactly the physical counts of the two mixed diagrams. -/
theorem selected_cutCounts (leg : (selected Q τ P σ).Chronology) (j : Fin h) :
    (vertical c).cutCounts (reorder Q.val τ) (reorder P.val σ) j =
      counts ((selected Q τ P σ).oldShape leg (j.val+1)).transpose
        ((selected Q τ P σ).emittedShape leg j.val).transpose := by
  have hp : (vertical c).p ∘ reorder P.val σ =
      fun i => ((selected Q τ P σ).p i).map Neg.neg :=
    funext (selected_vertical_p c Q τ P σ)
  rw [SignedWindow.Data.Physical.cutCounts, hp]
  exact current_counts c _ leg j


/-- The two pre-step diagrams have the same cells on the detour
diagonal. A cell strictly above the new one already belonged to the
old diagram. A cell below would force the new one into the output. -/
private theorem diagonal_equal {L L' U : YoungDiagram} {d : ℕ × ℕ}
    (sub : L ≤ U) (out : d ∉ U) (ins : L'.cells = insert d L.cells)
    (x : ℤ) (hx : (d.1 : ℤ) - d.2 = x) :
    mass (fun y => flag (x ≤ y)) U.transpose - mass (fun y => flag (x < y)) U.transpose =
      mass (fun y => flag (x ≤ y)) L.transpose - mass (fun y => flag (x < y)) L.transpose := by
  rw [transpose_mass, transpose_mass, transpose_mass, transpose_mass,
    ← Finset.sum_sub_distrib, ← Finset.sum_sub_distrib]
  symm
  apply Finset.sum_subset (show L.cells ⊆ U.cells from sub)
  rintro ⟨i,k⟩ hu hl
  by_cases eq : (i : ℤ) - k = x
  · exfalso
    have dn : ¬ (d.1 ≤ i ∧ d.2 ≤ k) := fun g => out (U.up_left_mem g.1 g.2 hu)
    have hd : d ∈ L'.cells := by rw [ins]; exact Finset.mem_insert_self _ _
    have h : (i,k) ∈ L'.cells := L'.up_left_mem (show i ≤ d.1 by omega)
      (show k ≤ d.2 by omega) hd
    rw [ins, Finset.mem_insert] at h
    rcases h with h | h
    · exact out (h ▸ hu)
    · exact hl h
  · change flag (x ≤ (i : ℤ) - k) - flag (x < (i : ℤ) - k) = 0
    unfold flag
    split_ifs <;> omega

/-- The mixed pair has signed multiplicity minus one at a detour.
This supplies the sign identity without an extra assumption on counts. -/
theorem detour_gap (good : w.Chronology) (pad : Padded b) (j : Fin h)
    (eq : w.p j = some (w.q j)) :
    let D := counts (w.oldShape good (j.val+1)).transpose (w.emittedShape good j.val).transpose
    D.ge (-w.q j) = D.gt (-w.q j) - 1 := by
  obtain ⟨d,hl,hu,ins,_⟩ := w.detour_cell good pad j ((w.geometric_detour good pad j).mpr eq)
  have hx := w.old_mass good pad j id
  rw [eq, transpose_mass, transpose_mass, ins, Finset.sum_insert hl, add_sub_cancel_right] at hx
  have same := diagonal_equal (w.geometric_horizontal good j.val).1 hu ins (-w.q j) hx
  have ge := w.old_mass good pad j (fun y => flag (-w.q j ≤ y))
  have gt := w.old_mass good pad j (fun y => flag (-w.q j < y))
  simp only [eq, Option.elim_some, flag, le_refl, if_true, lt_self_iff_false, if_false] at ge gt
  dsimp only [counts]
  unfold flag at *
  omega


/-- Actual detours have trivial phase in the decorated network. -/
theorem selected_detour_phase (leg : (selected Q τ P σ).Chronology) (j : Fin h)
    (bad : ¬ (selected Q τ P σ).oldShape leg (j.val+1) ≤
      (selected Q τ P σ).emittedShape leg j.val) :
    (vertical c).cutPhase ((vertical c).cutCounts (reorder Q.val τ) (reorder P.val σ) j)
      (reorder Q.val τ j) (reorder P.val σ j) = 1 := by
  let z := selected Q τ P σ
  have eq := (z.geometric_detour leg (diagram_padded c) j).mp bad
  rw [SignedWindow.Data.Physical.cutPhase_eq]
  apply VerticalPhase.detour
  · change (vertical c).p (reorder P.val σ j) = some (-z.q j)
    rw [selected_vertical_p c Q τ P σ j, eq]
    rfl
  · change ((vertical c).cutCounts (reorder Q.val τ) (reorder P.val σ) j).ge (-z.q j) =
      ((vertical c).cutCounts (reorder Q.val τ) (reorder P.val σ) j).gt (-z.q j) - 1
    rw [selected_cutCounts c Q τ P σ leg j]
    exact z.detour_gap leg (diagram_padded c) j eq

end Window
end Fourier.Boundary.Nodes
