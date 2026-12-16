import Fourier.OpenRadixClean
import Fourier.MaskPositions

/-!
# Compact positions for the old-name sorting pass

A live mask can be stored by its inverse on the physical rows and
on the unmatched old columns. Both arrays omit the common prefix.
Every ordered representative has strictly increasing old-column
positions across all blocks, so one padded sorting network suffices.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Young UnitGrid Young.Cut.Panel Contents Edge
variable {g : Geometry} {r q i j k m n : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

include s x in
theorem endpoint_fit : g.right.card ≤ g.rank q := by
  let y := (rectangle s) (Pi.single x 1)
  have e : y ≠ 0 := by
    intro h
    have eq := (rectangle s).injective (h.trans (map_zero _).symm)
    exact one_ne_zero (by simpa using congrFun eq x : (1:ℂ) = 0)
  obtain ⟨u,_⟩ := Function.ne_iff.mp e
  have last := UnitGrid.Slice.balance (g := g) (r := r) (q := q) u
  exact (rowRank_mono g (Nat.zero_le r)).trans_eq last.symm

def oldSlot (b : Live s x) (i : Fin (left x 0)) : ℕ :=
  preimage b.val ((chain x 0).card + i.val) - g.left.card

def rowSlot (b : Live s x) (i : Fin (g.rank q - g.right.card)) : ℕ :=
  preimage b.val (g.right.card + i.val) - (chain x 0).card

theorem oldSlot_eq (b : Live s x) (i : Fin (left x 0)) :
    g.left.card + oldSlot s x b i = preimage b.val ((chain x 0).card + i.val) :=
  Nat.add_sub_of_le ((data s x).in_tail b.property (Nat.le_add_right _ _)
    ((Nat.add_lt_add_left i.isLt _).trans_eq (length x (Nat.zero_le q)).symm))

theorem oldSlot_lt (b : Live s x) (i : Fin (left x 0)) :
    oldSlot s x b i < g.rest q 0 := by
  have h : (chain x 0).card + i.val < g.rank 0 + g.rest q 0 :=
    ((Nat.add_lt_add_left i.isLt _).trans_eq (length x (Nat.zero_le q)).symm).trans_le
      ((endpoint_fit s x).trans_eq (g.rank_rest (Nat.zero_le q)))
  have lt : preimage b.val ((chain x 0).card + i.val) < g.left.card + g.rest q 0 :=
    image_lt _ h
  rw [← oldSlot_eq s x b i] at lt
  exact Nat.lt_of_add_lt_add_left lt

theorem oldSlot_injective (b : Live s x) : Function.Injective (oldSlot s x b) := by
  intro i j he
  have e := congrArg (g.left.card + ·) he
  dsimp only at e
  rw [oldSlot_eq,oldSlot_eq] at e
  exact Fin.ext (Nat.add_left_cancel (image_injective _ e))

theorem oldSlot_fits (b : Live s x) : left x 0 ≤ g.rest q 0 := by
  have inj : Function.Injective (fun i => (⟨oldSlot s x b i,oldSlot_lt s x b i⟩ :
      Fin (g.rest q 0))) := fun _ _ h => oldSlot_injective s x b (congrArg Fin.val h)
  simpa using Fintype.card_le_of_injective _ inj

theorem rowSlot_eq (b : Live s x) (i : Fin (g.rank q - g.right.card)) :
    (chain x 0).card + rowSlot s x b i = preimage b.val (g.right.card + i.val) := by
  apply Nat.add_sub_of_le
  by_contra! low
  have h := (assignment_frame s x b.val b.property).fixed _ low
  rw [wire_preimage] at h
  have := (data s x).colBound
  omega

theorem rowSlot_lt (b : Live s x) (i : Fin (g.rank q - g.right.card)) :
    rowSlot s x b i < g.rank q - (chain x 0).card := by
  have bound : g.right.card + i.val < g.rank 0 + g.rest q 0 := by
    rw [← g.rank_rest (Nat.zero_le q)]
    omega
  have lt : preimage b.val (g.right.card + i.val) < g.rank 0 + g.rest q 0 :=
    image_lt _ bound
  rw [← rowSlot_eq s x b i,← g.rank_rest (Nat.zero_le q)] at lt
  omega
theorem slots_injective : Function.Injective (fun b : Live s x => (oldSlot s x b,rowSlot s x b)) := by
  intro a b eq
  apply Subtype.ext
  apply wire_injective
  have he : preimage a.val = preimage b.val := by
    funext t
    by_cases lo : t < (chain x 0).card
    · have h (c : Live s x) : preimage c.val t = t :=
        image_injective (Young.Cut.base c.val)
          ((wire_preimage _ _).trans ((assignment_frame s x _ c.property).fixed _ lo).symm)
      rw [h,h]
    by_cases mid : t < g.right.card
    · let i : Fin (left x 0) := ⟨t - (chain x 0).card,by unfold left;omega⟩
      have ht : t = (chain x 0).card + i.val := (Nat.add_sub_of_le (le_of_not_gt lo)).symm
      rw [ht,← oldSlot_eq s x a i,← oldSlot_eq s x b i,(Prod.mk.inj eq).1]
    by_cases high : t < g.rank q
    · let i : Fin (g.rank q - g.right.card) := ⟨t - g.right.card,by omega⟩
      have ht : t = g.right.card + i.val := (Nat.add_sub_of_le (le_of_not_gt mid)).symm
      rw [ht,← rowSlot_eq s x a i,← rowSlot_eq s x b i,(Prod.mk.inj eq).2]
    rw [g.rank_rest (Nat.zero_le q)] at high
    unfold preimage
    rw [image_ge _ (le_of_not_gt high),image_ge _ (le_of_not_gt high)]
  funext t
  apply image_injective (Young.Cut.base b.val)⁻¹
  change preimage b.val (wire a.val _) = preimage b.val (wire b.val _)
  rw [preimage_wire,← he,preimage_wire]

theorem ordered_global (b : Sorted s x) : StrictMono (oldSlot s x b.val) := by
  intro a c ac
  have lo (i : Fin (left x 0)) : (chain x 0).card ≤ ((Young.Cut.tailBand _ _).slot i).val :=
    Young.Cut.tail_late _
  have hp : preimage b.val.val ((chain x 0).card + a.val) <
      preimage b.val.val ((chain x 0).card + c.val) := by
    let U := Young.Cut.tailBand (chain x 0).card (left x 0)
    have e : U.slot a < U.slot c := Nat.add_lt_add_left ac _
    change preimage _ (U.slot a).val < preimage _ (U.slot c).val
    obtain ⟨i,j,hj⟩ := (runs x).locate (U.slot a) (lo a)
    obtain ⟨l,t,ht⟩ := (runs x).locate (U.slot c) (lo c)
    rw [← hj,← ht] at e ⊢
    rcases lt_trichotomy i l with il|il|il
    · have cut := (runs x).mono (show i.val+1 ≤ l.val from il) l.isLt.le
      have ha := ((runs x).bounds i j).2.trans_le cut
      have hc := ((runs x).bounds l t).1
      have high (z : Fin ((chain x 0).card + left x 0)) :
          wire b.val.val (preimage b.val.val z.val) < g.right.card :=
        (wire_preimage _ _).trans_lt (z.isLt.trans_eq (length x (Nat.zero_le q)).symm)
      have test (z : Fin ((chain x 0).card + left x 0)) :
          z.val < (runs x).cut l.val ↔ preimage b.val.val z.val < g.rank l.val := by
        have h := threshold s x l.isLt.le b.val.val b.val.property _ (high z)
        rw [wire_preimage] at h
        exact h
      exact ((test _).mp ha).trans_le (le_of_not_gt (mt (test _).mpr hc.not_gt))
    · subst l
      have he : j < t := Nat.lt_of_add_lt_add_left e
      exact b.property i he
    · exact ((runs x).apart il t j).not_ge e.le |>.elim
  rw [← oldSlot_eq s x b.val a,← oldSlot_eq s x b.val c] at hp
  exact Nat.lt_of_add_lt_add_left hp

def shortName (τ : (colors x).Names) : GroupN (left x 0) :=
  (Young.Cut.tail_surjective ((colors x).fixed τ)).choose

theorem shortName_eq (τ : (colors x).Names) :
    (Young.Cut.tailBand (chain x 0).card (left x 0)).embed (shortName x τ) =
      (colors x).relabel τ :=
  (Young.Cut.tail_surjective ((colors x).fixed τ)).choose_spec

theorem shortName_injective : Function.Injective (shortName x) := by
  intro p u e
  apply OldNames.injective (runs x) rfl
  exact (shortName_eq x p).symm.trans ((congrArg _ e).trans (shortName_eq x u))

theorem shortName_sign (τ : (colors x).Names) :
    Equiv.Perm.sign (shortName x τ) = Equiv.Perm.sign ((colors x).relabel τ) := by
  rw [← shortName_eq]
  exact (Equiv.Perm.sign_extendDomain _ _).symm

theorem Linked.old {a b : Live s x} {τ : (colors x).Names}
    (e : Linked x τ a.val b.val) :
    oldSlot s x a = oldSlot s x b ∘ ⇑((shortName x τ)⁻¹ : GroupN (left x 0)) := by
  funext i
  apply Nat.add_left_cancel (n := g.left.card)
  rw [Function.comp_apply,oldSlot_eq,oldSlot_eq]
  apply image_injective (Young.Cut.base a.val)
  change wire a.val (preimage _ _) = wire a.val (preimage _ _)
  change wire a.val = _ at e
  rw [wire_preimage,e,Function.comp_apply,wire_preimage,← shortName_eq]
  let T := Young.Cut.tailBand (chain x 0).card (left x 0)
  let p := shortName x τ
  change (T.slot i).val = image (T.embed p) (T.slot (p⁻¹ i)).val
  rw [image_at,show T.embed p (T.slot (p⁻¹ i)) = T.slot (p (p⁻¹ i)) from
    Equiv.Perm.extendDomain_apply_image _ (Equiv.ofInjective T.slot T.inj) _]
  simp

theorem Linked.row {a b : Live s x} {τ : (colors x).Names}
    (e : Linked x τ a.val b.val) : rowSlot s x a = rowSlot s x b := by
  funext i
  apply Nat.add_left_cancel (n := (chain x 0).card)
  rw [rowSlot_eq,rowSlot_eq]
  apply image_injective (Young.Cut.base a.val)
  change wire a.val (preimage _ _) = wire a.val (preimage _ _)
  change wire a.val = _ at e
  rw [wire_preimage,e,Function.comp_apply,wire_preimage,image_ge]
  exact (length x (Nat.zero_le q)).symm.le.trans (Nat.le_add_right _ _)

end Fourier.RectangleSchedule.Geometry.Inbound
