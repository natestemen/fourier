import Fourier.OpenLaneBlocks

/-!
# The closed position formulas give a weighted bijection

Knowing every physical input permutation determines all late images
of the mask. The remaining increasing images and then the original
old permutations are forced. The independent permutation registers
and our physical inputs therefore have a one-to-one correspondence.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

private theorem tail_bound (a b : Young.Cut.Mask m k) (t : ℕ) (ht : t < m)
    (same : ∀ z, m ≤ z → wire a z = wire b z)
    (earlier : ∀ z < t, wire a z = wire b z) :
    wire b t ≤ wire a t := by
  let z := preimage b (wire a t)
  have hz : wire b z = wire a t := wire_preimage _ _
  have hi : z < m := by
    by_contra! bad
    have e := image_injective (Young.Cut.base a) ((same _ bad).trans hz)
    have : z = t := e
    omega
  have lo : t ≤ z := by
    by_contra! bad
    have e := image_injective (Young.Cut.base a) ((earlier _ bad).trans hz)
    have : z = t := e
    omega
  rcases lo.eq_or_lt with e|lt
  · exact (congrArg (wire b) e).trans hz |>.le
  exact ((ColumnStart.wire_increasing b lt hi).trans_eq hz).le

theorem agree_late {a b : Young.Cut.Mask m k} (same : ∀ z, m ≤ z → wire a z = wire b z) :
    a = b := by
  apply wire_injective
  funext t
  induction t using Nat.strong_induction_on with
  | h t ih =>
    by_cases ht : t < m
    · exact le_antisymm (tail_bound b a t ht (fun z h => (same z h).symm)
        (fun z h => (ih z h).symm)) (tail_bound a b t ht same ih)
    exact same _ (le_of_not_gt ht)

theorem enclosing (g : Geometry) {t : ℕ} (lo : g.rank 0 ≤ t) (up : t < g.rank q) :
    ∃ j : Fin q, g.rank j.val ≤ t ∧ t < g.rank j.val + g.capacity (col j.val) := by
  induction q with
  | zero => omega
  | succ q ih =>
    by_cases h : t < g.rank q
    · obtain ⟨j,e⟩ := ih h
      exact ⟨j.castSucc,e⟩
    exact ⟨Fin.last q,not_lt.mp h,up⟩

theorem Explains.mask {u v : A s x} {p : Full g r q}
    (a : Explains s x u p) (b : Explains s x v p) : u.1 = v.1 := by
  apply Subtype.ext
  apply agree_late
  intro t lo
  by_cases up : t < g.rank q
  · obtain ⟨j,h,high⟩ := enclosing g lo up
    let z : Fin (g.capacity (col j.val)) := ⟨t-g.rank j.val,by omega⟩
    let i := p.2 j z
    have e : t = g.rank j.val + image (p.2 j)⁻¹ i.val := by
      rw [image_at,show (p.2 j)⁻¹ i = z from (p.2 j).symm_apply_apply _]
      exact (Nat.add_sub_of_le h).symm
    rw [e]
    by_cases early : i.val < old x j.val
    · rw [a.fresh j _ early,b.fresh j _ early]
    obtain ⟨l,hl,hit,idx⟩ := hit_address s x u.1 j.isLt (le_of_not_gt early) i.isLt
    rw [← idx]
    exact (a.hit ⟨l,hl⟩ j hit).trans (b.hit ⟨l,hl⟩ j hit).symm
  rw [g.rank_rest (Nat.zero_le q)] at up
  exact (image_ge _ (le_of_not_gt up)).trans (image_ge _ (le_of_not_gt up)).symm

theorem Explains.unique {u v : A s x} {p : Full g r q}
    (a : Explains s x u p) (b : Explains s x v p) : u = v := by
  have eq := a.mask s x b
  refine Prod.ext eq ?_
  funext i
  apply inv_injective
  apply Equiv.ext
  intro t
  have h := a.earlier i _ t.isLt
  rw [eq,← b.earlier i _ t.isLt] at h
  have z := Nat.add_left_cancel (image_injective (Young.Cut.base v.1.val) h)
  rw [image_at,image_at] at z
  exact Fin.ext z

theorem same_size : Fintype.card (A s x) = Fintype.card (Full g r q) := by
  let e := Equiv.subtypeEquivRight (fun b => (raw_live s x b).symm)
  let f := Equiv.prodCongr e (Equiv.refl (rowColors x).Names)
  exact Fintype.card_congr (f.trans (Shuffle.assigned s x).run)

def allLanes : A s x ≃ Full g r q := by
  let f := fun a => (explain s x a).choose
  refine Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨?_,same_size s x⟩)
  intro a b h
  have ea : Explains s x a (f a) := (explain s x a).choose_spec.1
  exact ea.unique s x (h.symm ▸ (show Explains s x b (f b) from (explain s x b).choose_spec.1))

theorem realizes (u : A s x) :
    Explains s x u (allLanes s x u) ∧
      value (allLanes s x u) = raw s x u.1.val * (Shuffle.oldRows x).amp u.2 :=
  (explain s x u).choose_spec

theorem positions (p : Full g r q) : Explains s x ((allLanes s x).symm p) p := by
  simpa using (realizes s x ((allLanes s x).symm p)).1

theorem amplitude (p : Full g r q) :
    value p = raw s x ((allLanes s x).symm p).1.val *
      (Shuffle.oldRows x).amp ((allLanes s x).symm p).2 := by
  simpa using (realizes s x ((allLanes s x).symm p)).2

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
