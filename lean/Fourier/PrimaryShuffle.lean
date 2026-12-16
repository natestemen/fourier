import Fourier.OpenCompression
import Fourier.PanelRanks

/-!
# Stable block exchange past the unchanged old matching

A packet assignment records the positions before restoring the earlier
deletion register. Restoring it acts inside the initial segment. Hence
all three active cuts can be computed before that restoration, and
transport of an entire assignment commutes with it.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.Cut Young.Cut.Panel
variable {n d m k i : ℕ} {a : Mask m k} {b c : Mask n d}
  {P : Plan (n+d)}

theorem wire_motion (p : GroupN (n+d)) (b : Mask n d) (i : ℕ) :
    wire (move p b) (image (Young.Cut.rank p b) i) = image p (wire b i) := by
  have e := decompose p b
  rw [pack_mul] at e
  rw [wire,wire,← image_embed _ d i,← image_mul,e,image_mul]

theorem wire_slot (b : Mask n d) (i : Fin n) : wire b i.val = (slot b i).val :=
  image_at _ (i.castAdd _)

theorem image_initial (p : GroupN n) {t : ℕ} (lo : n ≤ t) :
    image p i < t ↔ i < t := by
  by_cases h : i < n
  · exact iff_of_true ((image_lt p h).trans_le lo) (h.trans_le lo)
  · rw [image_ge p (by omega)]

theorem join_prior (eq : wire c = wire a ∘ wire b) {t : ℕ} (lo : m+k ≤ t) :
    prior (slot c) t = prior (slot b) t := by
  unfold prior
  congr 1
  ext i
  simp only [Finset.mem_filter,Finset.mem_univ,true_and,← wire_slot,eq,Function.comp_apply]
  exact image_initial _ lo

theorem join_plan (eq : wire c = wire a ∘ wire b) (lo : m+k ≤ P.a) :
    P.onList (slot c) = P.onList (slot b) := by
  simp only [Plan.onList,join_prior eq lo,join_prior eq (lo.trans P.ab),
    join_prior eq (lo.trans (P.ab.trans P.bc))]

theorem plan_fixed (p : Plan n) (lo : i < p.a) : image p.perm i = i := by
  have hi := lo.trans_le (p.ab.trans (p.bc.trans p.fit))
  rw [image,dif_pos hi,p.at_slot,if_pos lo]

theorem plan_early (p : Plan n) {t : ℕ} (lo : t ≤ p.a) :
    image p.perm i < t ↔ i < t := by
  by_cases h : i < t
  · rw [plan_fixed p (h.trans_le lo)]
  have late : ¬image p.perm i < t := by
    intro e
    exact h ((image_injective _ (plan_fixed p (e.trans_le lo))) ▸ e)
  exact iff_of_false late h

theorem plan_commute (p : Plan n) (u : GroupN m) (lo : m ≤ p.a) :
    image p.perm (image u i) = image u (image p.perm i) := by
  by_cases h : i < m
  · rw [plan_fixed p ((image_lt _ h).trans_le lo),plan_fixed p (h.trans_le lo)]
  · rw [image_ge u (by omega),image_ge u (not_lt.mp (mt (plan_early p lo).mp h))]

theorem join_motion (eq : wire c = wire a ∘ wire b) (lo : m+k ≤ P.a) :
    wire (move P.perm c) = wire a ∘ wire (move P.perm b) := by
  have e : Young.Cut.rank P.perm b = Young.Cut.rank P.perm c := by
    rw [Plan.rank_action,Plan.rank_action,join_plan eq lo]
  funext i
  obtain ⟨t,rfl⟩ := image_surjective (Young.Cut.rank P.perm b) i
  rw [Function.comp_apply,wire_motion,e,wire_motion,eq,Function.comp_apply]
  exact plan_commute _ _ lo

theorem Frame.prior (fr : Frame m k n (n+d) (wire b)) (mn : m ≤ n)
    (mk : m ≤ k) (lo : k ≤ P.a) : m ≤ (P.onList (slot b)).a := by
  by_contra! bad
  let i : Fin n := ⟨(P.onList (slot b)).a,bad.trans_le mn⟩
  have h : (slot b i).val < P.a := by
    rw [← wire_slot,fr.fixed _ bad]
    exact bad.trans_le (mk.trans lo)
  exact (Nat.lt_irrefl i.val) ((prior_iff (slots_increasing b) _ i).mpr h)

theorem Frame.move (fr : Frame m k n (n+d) (wire b)) (mn : m ≤ n) (mk : m ≤ k)
    (lo : k ≤ P.a) : Frame m k n (n+d) (wire (Young.Cut.move P.perm b)) := by
  let Q := P.onList (slot b)
  have start : m ≤ Q.a := fr.prior mn mk lo
  have eq (j : ℕ) : wire (Young.Cut.move P.perm b) (image Q.perm j) =
      image P.perm (wire b j) := by rw [← Plan.rank_action];exact wire_motion _ _ _
  constructor
  · intro i hi
    have h := eq i
    rw [plan_fixed Q (hi.trans_le start),fr.fixed _ hi,plan_fixed P (hi.trans_le (mk.trans lo))] at h
    exact h
  · intro i hi top
    obtain ⟨j,rfl⟩ := image_surjective Q.perm i
    have hj := (image_initial Q.perm le_rfl).mp top
    have lj := (plan_early Q start).not.mp (not_lt.mpr hi)
    have h := fr.placed j (not_lt.mp lj) hj
    rw [eq]
    exact ⟨not_lt.mp ((plan_early P lo).not.mpr (not_lt.mpr h.1)),image_lt _ h.2⟩

end Fourier.RectangleSchedule.UnitGrid
