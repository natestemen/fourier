import Fourier.OpenProduct

/-!
# Reading every old column boundary from assignment images

For an unmatched source, being among the first j physical columns is
equivalent to landing before the j-th old chain size. A thin subdivision
realizes every possible physical boundary, including flat steps. Thus
two compatible assignments can differ on the old slots only by
permutations inside the coarser runs.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Contents Edge
variable {r q i j m n k : ℕ} {g : Geometry}

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q)

theorem scatter_frame (hj : j ≤ q) (y : g.Seam r q j) (h : Fits x y)
    (b : g.Pending q j) (nz : scatter s x y h (emptyMask _ _) b ≠ 0) :
    Across x j (wire b) := by
  by_contra bad
  let F := fun f : ℕ → ℕ => if f = wire b then (1:ℂ) else 0
  have e := test_scatter s x hj y h (emptyMask _ _)
    F (fun _ => 0) (by
      intro f _ fr
      rw [wire_emptyMask,Function.id_comp]
      exact if_neg fun eq : f = wire b => bad (eq ▸ fr))
  apply nz
  simpa [F,(wire_injective _ _).eq_iff,mul_ite] using e

theorem scatter_threshold (hi : i ≤ q) {j : ℕ} (hj : j ≤ i) (y : g.Seam r q j)
    (h : Fits x y) (b : g.Pending q j) (nz : scatter s x y h (emptyMask _ _) b ≠ 0)
    (t : ℕ) (ht : wire b t < g.right.card) :
    wire b t < (chain x i).card ↔ t < g.rank i := by
  rcases hj.eq_or_lt with e|lt
  · subst j
    have fr := scatter_frame s x hi y h b nz
    constructor
    · intro lo
      have eq : wire b t = t := image_injective (Young.Cut.base b) (fr.fixed _ lo)
      have a : (chain x i).card ≤ g.rank i := by
        by_cases hq : i < q
        · let X := g.openSeam r hq y
          rw [h.low hq,← X.rank_eq hq]
          exact X.old_le le_rfl
        · obtain rfl : i = q := by omega
          rw [final]
          have le := Young.Cut.Panel.rowRank_mono g (Nat.zero_le r)
          exact le.trans_eq (Slice.balance (g.lastSeam r i y)).symm
      exact eq ▸ lo.trans_le a
    · intro low
      by_cases high : t < (chain x i).card
      · exact (fr.fixed _ high).trans_lt high
      exact (ht.not_ge (fr.placed _ (le_of_not_gt high) low).1).elim
  have step := lt.trans_le hi
  obtain ⟨⟨c,d⟩,rfl⟩ := (g.joinMask step).surjective b
  rw [← combine_empty x step,scatter_step] at nz
  have e : wire (g.joinMask step (c,d)) = wire c ∘ wire d := wire_join _ _ _
  rw [e,Function.comp_apply] at ht ⊢
  rw [scatter_threshold hi lt _ (h.next s step) c (right_ne_zero_of_mul nz) _ ht]
  have fit : g.rank j + g.capacity (col j) ≤ g.rank i := g.rank_mono lt
  by_cases bound : t < g.rank j + g.capacity (col j)
  · exact iff_of_true ((image_lt (Young.Cut.base d) bound).trans_le fit) (bound.trans_le fit)
  rw [wire,image_ge _ (by omega)]
termination_by i-j
decreasing_by omega

theorem threshold (hi : i ≤ q) (b : g.Pending q 0) (nz : assignment s x b ≠ 0)
    (t : ℕ) (ht : wire b t < g.right.card) :
    wire b t < (chain x i).card ↔ t < g.rank i :=
  scatter_threshold s x hi (Nat.zero_le _) _ (initialFits x) b nz t ht

end Inbound

namespace Packet

variable {L R K : YoungDiagram} {d : ℕ} (u : Packet L R K d)

/-- All assignments carry the same cut on the old word. -/
def CutAt (i m : ℕ) :=
  ∀ b, u.assign b ≠ 0 → ∀ t, wire b t < R.card → (wire b t < m ↔ t < i)

def Dense : Prop :=
  ∀ i, L.card ≤ i → i ≤ L.card+d → ∃ m, m ≤ R.card ∧ u.CutAt i m

end Packet


namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q)

theorem dense (thin : ∀ i < q, g.capacity (col i) ≤ 1) : (data s x).Dense := by
  intro k lo hi
  have full : k ≤ g.rank q := hi.trans_eq (g.rank_rest (Nat.zero_le q)).symm
  have exists_rank {a : ℕ} (ha : a ≤ q) (le : k ≤ g.rank a) :
      ∃ i ≤ a, g.rank i = k := by
    induction a with
    | zero => exact ⟨0,le_rfl,le_antisymm lo le⟩
    | succ a ih =>
      by_cases he : k = g.rank (a+1)
      · exact ⟨_,le_rfl,he.symm⟩
      rw [rank] at le he
      have h := thin a ha
      obtain ⟨i,hi,eq⟩ := ih (by omega) (by omega)
      exact ⟨i,by omega,eq⟩
  obtain ⟨i,h,e⟩ := exists_rank le_rfl full
  refine ⟨(chain x i).card,(mono x h le_rfl).trans_eq (congrArg YoungDiagram.card (final x)),?_⟩
  rw [← e]
  exact threshold s x h

end Inbound

namespace Packet
variable {L R K : YoungDiagram} {d : ℕ} {u w : Packet L R K d}

private theorem segment_size {m n N : ℕ} (p : GroupN N) (hm : m ≤ N) (hn : n ≤ N)
    (e : ∀ t < N, image p t < m ↔ t < n) : m = n := by
  have inj : Function.Injective (fun t : Fin n => (⟨image p t.val,
      (e _ (t.isLt.trans_le hn)).mpr t.isLt⟩ : Fin m)) := by
    intro a b eq;exact Fin.ext (image_injective p (congrArg Fin.val eq))
  have onto : Function.Surjective (fun t : Fin n => (⟨image p t.val,
      (e _ (t.isLt.trans_le hn)).mpr t.isLt⟩ : Fin m)) := by
    intro a
    let t := image p⁻¹ a.val
    have h : image p t = a.val := by unfold t;rw [← image_mul,mul_inv_cancel,image_id];rfl
    have ht := (e t (image_lt p⁻¹ (a.isLt.trans_le hm))).mp (h.trans_lt a.isLt)
    exact ⟨⟨t,ht⟩,Fin.ext h⟩
  simpa using (Fintype.card_congr (Equiv.ofBijective _ ⟨inj,onto⟩)).symm

theorem Relative.cuts {b c : Full L d} {p : RelativePerm K R} (hp : Relative K R b c p)
    (hb : u.assign b ≠ 0) (hc : w.assign c ≠ 0) (dense : u.Dense)
    {i n : ℕ} (lo : L.card ≤ i) (hi : i ≤ L.card + d) (hn : n ≤ R.card)
    (cut : w.CutAt i n) (t : ℕ) (ht : t < R.card) :
    image p t < n ↔ t < n := by
  obtain ⟨m,hm,e⟩ := dense i lo hi
  have same (a : ℕ) (ha : a < R.card) : image p a < m ↔ a < n := by
    obtain ⟨j,rfl⟩ := image_surjective (Young.Cut.base c) a
    have hb' : wire b j = image p (wire c j) := congrFun hp.2 j
    have bound : wire b j < R.card := by
      rw [hb']
      exact (image_lt p (ha.trans_eq u.size)).trans_eq u.size.symm
    exact ((congrArg (· < m) hb').symm.to_iff.trans (e b hb j bound)).trans
      (cut c hc j ha).symm
  have eq : m = n := segment_size p (hm.trans_eq u.size) (hn.trans_eq u.size)
    (fun j hj => same j (hj.trans_eq u.size.symm))
  subst m
  exact same t ht

end Packet
end Fourier.RectangleSchedule.Geometry
