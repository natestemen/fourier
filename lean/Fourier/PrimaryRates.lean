import Fourier.PrimarySlots

/-!
# The panel exterior subledger

The public job schedule gives a gate and live-work bill. Any order
of the same indexed invocations has that bill and fits the precision
slots. In particular inverses may be run in reverse order.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout FiniteExterior ExteriorRates ExteriorSteps Hybrid Finset
variable {b N n p r : ℕ}

def planAt (n p r : ℕ) (i : Visit b N) :=
  assign ((tasks b).get i.1) N n p r i.2

def panelFactor : ℝ := 4 * (M:ℝ)^2 * (432*7)

theorem panelFactor_pos : 0 ≤ panelFactor := by unfold panelFactor; positivity

theorem panel_volume (deep : Deep b N) :
    Volume b N (panelFactor * layoutFactor b) (visits b N) (planAt n p r) := by
  have sch := deep.schedule
  have ht : 1 ≤ t b := le_trans (by decide) sch.t_min
  have hm : 1 ≤ M := Nat.pow_pos (by decide)
  have big : 1 ≤ (2*M*t b)^2 := Nat.pow_pos (Nat.mul_pos (Nat.mul_pos (by decide) hm) ht)
  have count : (univ : Finset (Fin (tasks b).length)).card ≤ (2*M*t b)^2 := by
    rw [card_univ,Fintype.card_fin,task_length]
    exact Nat.pow_le_pow_left (Nat.mul_le_mul_right _ sch.chunk_count) _
  have e : panelFactor * layoutFactor b =
      (((2*M*t b)^2 : ℕ) : ℝ) * (432 * 7 * factor b ^ 2) := by
    unfold panelFactor layoutFactor factor
    push_cast
    ring
  rw [e,visits]
  exact Volume.encounters (plans := planAt n p r) (fun i _ => assigned_volume deep _)
    (mul_nonneg (by norm_num) (sq_nonneg _)) (by exact_mod_cast big) (by exact_mod_cast count)

theorem panel_bill (prices : Prices) (deep : Deep b N) (area : N ≤ 2*n) (slots : r ≤ b^10) :
    Local n p (panelFactor * prices.G * 8^7) (panelFactor * prices.M * 8^6)
      ⟨.panel,b⟩ N r (∑ i ∈ visits b N, prices.gates (planAt n p r i))
        ((visits b N).sup (fun i => prices.live (planAt n p r i))) :=
  (panel_volume deep).localBill prices .panel deep.pos area slots
    (fun i _ => assigned_encoding deep area i.2) panelFactor_pos le_rfl

abbrev Order (b N : ℕ) := Fin (visits b N).card ≃ ↥(visits b N)

def defaultOrder (b N : ℕ) : Order b N :=
  (Fintype.equivFinOfCardEq (Fintype.card_coe (visits b N))).symm

theorem volume_in_order (deep : Deep b N) (order : Order b N) :
    Volume b N (panelFactor * layoutFactor b) univ (fun i => planAt n p r (order i).val) := by
  have h := panel_volume (n := n) (p := p) (r := r) deep
  refine ⟨h.nonneg,?_,fun i _ => h.peak _ (order i).property⟩
  have total := h.total
  rw [← sum_coe_sort (visits b N) (fun i => ((planAt n p r i).K : ℝ)),
    ← Equiv.sum_comp order] at total
  exact total

theorem panel_steps {E : Type*} [NormedAddCommGroup E]
    (order : Order b N) (ops : Fin (visits b N).card → Invocation E × Bool)
    (prices : Prices) (price : Step E → ℕ) (deep : Deep b N) (area : N ≤ 2*n)
    (uses : ∀ i, (ops i).1.plan = planAt n p (b^10) (order i).val)
    (gate : ∀ i, price (lower (ops i)) ≤ prices.gates (ops i).1.plan) :
    Local n p (panelFactor * prices.G * 8^7) (panelFactor * prices.M * 8^6)
      ⟨.panel,b⟩ N (b^10) (cost price ((List.ofFn ops).map lower))
      (univ.sup (fun i => prices.live (ops i).1.plan)) ∧
    Within n p ((List.ofFn ops).map lower) (b^10) := by
  refine frame_fields ops .panel prices price deep.pos area le_rfl
    ((visit_slots deep).trans (Nat.pow_le_pow_right deep.pos (by decide))) ?_ ?_
    gate panelFactor_pos ?_
  · intro i;rw [uses];exact assigned_precision _
  · intro i;rw [uses];exact assigned_encoding deep area _
  · simp_rw [uses];exact volume_in_order deep order

end Fourier.Primary
