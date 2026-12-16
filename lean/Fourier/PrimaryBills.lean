import Fourier.PrimaryVolume

/-!
# Exterior ledger for both sorts of meeting

The jobs are indexed by public slots, including inactive ones. Each
task uses exactly one of the mixed rectangle and the disjoint union
of two virtual sweeps with the active program. The price hypothesis
concerns per-slot mode counts only.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout PanelScale Finset ExteriorRates
open FiniteExterior (Plan)
variable {b N : ℕ} {d : ℝ}

theorem enlarge {α : Type} {s : Finset α} {p : α → Plan} {c e : ℝ}
    (h : Volume b N c s p) (le : c ≤ e) : Volume b N e s p := by
  have z : 0 ≤ Z b N := by unfold Z; positivity
  exact ⟨h.nonneg.trans le,h.total.trans (mul_le_mul_of_nonneg_left le (by positivity)),
    fun i hi => (h.peak i hi).trans (mul_le_mul_of_nonneg_left le (sq_nonneg _))⟩

theorem disjoint {α β : Type} {s : Finset α} {t : Finset β} {p : α ⊕ β → Plan}
    {c e : ℝ} (a : Volume b N c s (fun i => p (.inl i)))
    (v : Volume b N e t (fun i => p (.inr i))) :
    Volume b N (c+e) (s.disjSum t) p := by
  rw [show p = Sum.elim (fun i => p (.inl i)) (fun i => p (.inr i)) by
    funext x; cases x <;> rfl]
  exact a.add v

theorem noJobs {α : Type} (p : α → Plan) : Volume b N 0 ∅ p := by
  constructor <;> simp

abbrev MixedJobs (m : Task b) (N : ℕ) :=
  Fin (leftCaps m (cutWidth b N)).length × Fin (rightCaps m (cutWidth b N)).length
abbrev EqualJobs (m : Task b) (N : ℕ) := Fin (virtualSlots m N) ⊕ Fin (activeSlots b)
abbrev Jobs (m : Task b) (N : ℕ) := MixedJobs m N ⊕ EqualJobs m N

def jobs (m : Task b) (N : ℕ) : Finset (Jobs m N) :=
  if m.same (cutWidth b N) then disjSum ∅ (univ.disjSum univ)
  else (univ ×ˢ univ).disjSum ∅

def PricesFit (m : Task b) (N : ℕ) (d : ℝ) (p : Jobs m N → Plan) : Prop :=
  if m.same (cutWidth b N) then
    (∀ i, ((p (.inr (.inl i))).K : ℝ) ≤ d * Real.sqrt N) ∧
    (∀ i, ((p (.inr (.inr i))).K : ℝ) ≤ d * Z b N)
  else
    ∀ i j, ((p (.inl (i,j))).K : ℝ) ≤ d * (1 + ((leftCaps m (cutWidth b N)).get i : ℝ) +
      ((rightCaps m (cutWidth b N)).get j : ℝ))

theorem active_bill (deep : Deep b N) (hd : 0 ≤ d)
    (p : Fin (activeSlots b) → Plan) (cap : ∀ i, ((p i).K : ℝ) ≤ d * Z b N) :
    Volume b N (9 * (2 * factor b ^ 2) * d) univ p := by
  have h := factor_one deep.schedule
  refine active_cells deep.pos deep.2.1 (by nlinarith : 1 ≤ 2 * factor b ^ 2) hd ?_
    (fun _ => cutWidth b N) (fun _ => 0) ?_ ?_ ?_
  · rw [card_univ,Fintype.card_fin]; exact activeSlots_le deep.schedule
  · intro i _
    exact deep.cut_price.trans (mul_le_mul_of_nonneg_right (by norm_num) deep.zpos.le)
  · intro i _
    rw [Nat.cast_zero]
    exact mul_nonneg (by norm_num) deep.zpos.le
  · intro i _
    apply (cap i).trans
    apply mul_le_mul_of_nonneg_left _ hd
    have e : Z b N ≤ (cutWidth b N : ℝ) := Nat.le_ceil _
    dsimp only
    rw [Nat.cast_zero]
    linarith

theorem virtual_bill (deep : Deep b N) (hd : 0 ≤ d)
    (m : Task b) (same : m.same (cutWidth b N) = true)
    (p : Fin (virtualSlots m N) → Plan) (cap : ∀ i, ((p i).K : ℝ) ≤ d * Real.sqrt N) :
    Volume b N (2 * (24 * factor b) * d) univ p := by
  have h := factor_one deep.schedule
  obtain ⟨a,c⟩ := virtual_length deep.pos deep.ambient
  refine virtual_cells deep.pos deep.ambient (by linarith : 1 ≤ 24 * factor b)
    hd c a ?_ (fun i _ => cap i)
  rw [card_univ,Fintype.card_fin]
  exact virtualSlots_le deep m same

theorem mixed_bill (deep : Deep b N) (hd : 0 ≤ d)
    (m : Task b) (opp : m.same (cutWidth b N) = false) (p : MixedJobs m N → Plan)
    (cap : ∀ i j, ((p (i,j)).K : ℝ) ≤ d * (1 + ((leftCaps m (cutWidth b N)).get i : ℝ) +
      ((rightCaps m (cutWidth b N)).get j : ℝ))) :
    Volume b N (3*(12 * factor b)^2*d) (univ ×ˢ univ) p := by
  have h := factor_one deep.schedule
  obtain ⟨x,y⟩ := opposite_caps m deep.schedule deep.cut_pos deep.cut_square opp
  refine mixed_cells deep.pos deep.2.1 (below deep.pos deep.ambient deep.2.2.le)
    _ (by linarith : 1 ≤ 12 * factor b) hd (leftCaps m (cutWidth b N)).get
    (rightCaps m (cutWidth b N)).get ?_ ?_ ?_ ?_ (fun i _ j _ => cap i j)
  · rw [card_univ,Fintype.card_fin];exact public_count deep x
  · rw [card_univ,Fintype.card_fin];exact public_count deep y
  · rw [list_mass]; exact public_mass deep.schedule deep _ _
  · rw [list_mass]; exact public_mass deep.schedule deep _ _

theorem meeting_bill (deep : Deep b N) (hd : 0 ≤ d)
    (m : Task b) (p : Jobs m N → Plan) (cap : PricesFit m N d p) :
    Volume b N (432 * d * factor b ^ 2) (jobs m N) p := by
  rw [jobs]
  rw [PricesFit] at cap
  split
  next same =>
    rw [if_pos same] at cap
    apply enlarge (disjoint (noJobs _) (disjoint (virtual_bill deep hd m same _ cap.1)
      (active_bill deep hd _ cap.2)))
    have h := factor_one deep.schedule
    have q : factor b ≤ factor b ^ 2 := by nlinarith
    nlinarith only [mul_le_mul_of_nonneg_right q hd,mul_nonneg hd (sq_nonneg (factor b))]
  next ne =>
    rw [if_neg ne] at cap
    apply enlarge (disjoint (mixed_bill deep hd m (Bool.eq_false_iff.mpr ne) _ cap) (noJobs _))
    exact le_of_eq (by ring)

end Fourier.Primary
