import Fourier.OpenNameSlots

/-!
# Physical positions of both old boundaries and the matching

After the common prefix is discarded a live assignment is completely
determined by the old-row positions, the old-column positions, and
the endpoints of its matched slots. The latter are indexed by physical
columns, with zero marking absence of a hit.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace
variable {g : Geometry} {r q i j k m n : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

def rowCount := g.left.card - (chain x 0).card
def rowRuns : Series ((chain x 0).card + rowCount x) r where
  g := g
  D := inputRows x
  valid := fun _ h => row_valid x h
  finish := by rw [row_top,rowCount,Nat.add_sub_of_le (row_card x)]

def rowColors := (rowRuns x).colors (n := (chain x 0).card) (k := rowCount x) rfl

def rowName (p : (rowColors x).Names) : GroupN (rowCount x) :=
  (Young.Cut.tail_surjective ((rowColors x).fixed p)).choose

theorem rowName_eq (p : (rowColors x).Names) :
    (Young.Cut.tailBand (chain x 0).card (rowCount x)).embed (rowName x p) =
      (rowColors x).relabel p :=
  (Young.Cut.tail_surjective ((rowColors x).fixed p)).choose_spec

theorem rowName_injective : Function.Injective (rowName x) := by
  intro p u e
  apply OldNames.injective (rowRuns x) rfl
  exact (rowName_eq x p).symm.trans ((congrArg _ e).trans (rowName_eq x u))

theorem rowName_sign (p : (rowColors x).Names) :
    Equiv.Perm.sign (rowName x p) = Equiv.Perm.sign ((rowColors x).relabel p) := by
  rw [← rowName_eq]
  exact (Equiv.Perm.sign_extendDomain _ _).symm

def oldRow (b : Live s x) (i : Fin (rowCount x)) : ℕ :=
  wire b.val ((chain x 0).card + i.val) - g.right.card

theorem oldRow_eq (b : Live s x) (i : Fin (rowCount x)) :
    g.right.card + oldRow s x b i = wire b.val ((chain x 0).card + i.val) := by
  have k := i.isLt
  unfold rowCount at k
  apply Nat.add_sub_of_le
  exact ((assignment_frame s x _ b.property).placed _ (Nat.le_add_right _ _) (by change _ < g.left.card; omega)).1

theorem oldRow_lt (b : Live s x) (i : Fin (rowCount x)) :
    oldRow s x b i < g.rank q - g.right.card := by
  have k := i.isLt
  unfold rowCount at k
  have h : wire b.val ((chain x 0).card + i.val) < g.rank q := by
    rw [g.rank_rest (Nat.zero_le q)]
    apply image_lt
    change _ < g.left.card + _
    omega
  rw [← oldRow_eq s x b i] at h
  omega

theorem oldRow_strict (b : Live s x) : StrictMono (oldRow s x b) := by
  intro i j hij
  have lo := j.isLt
  unfold rowCount at lo
  have h : wire b.val ((chain x 0).card + i.val) < wire b.val ((chain x 0).card + j.val) := by
    let u := Young.Cut.slots_increasing b.val
    let z (a : Fin (rowCount x)) : Fin (g.rank 0) :=
      ⟨(chain x 0).card + a.val,by
        have ha := a.isLt
        unfold rowCount at ha
        change _ < g.left.card
        omega⟩
    exact (wire_slot b.val (z i)).trans_lt ((Fin.lt_def.mp
      (u (show z i < z j from Nat.add_lt_add_left hij _))).trans_eq (wire_slot b.val (z j)).symm)
  rw [← oldRow_eq s x b i,← oldRow_eq s x b j] at h
  exact Nat.lt_of_add_lt_add_left h

theorem oldRow_fits (b : Live s x) : rowCount x ≤ g.rank q - g.right.card := by
  have inj : Function.Injective (fun i => (⟨oldRow s x b i,oldRow_lt s x b i⟩ :
      Fin (g.rank q - g.right.card))) := fun _ _ h =>
    (oldRow_strict s x b).injective (congrArg Fin.val h)
  simpa using Fintype.card_le_of_injective _ inj

def hitMap (b : Live s x) (i : Fin (g.rest q 0)) : ℕ :=
  let a := wire b.val (g.left.card + i.val)
  if a < g.right.card then 0 else a - g.right.card + 1

theorem hitMap_le (b : Live s x) (i : Fin (g.rest q 0)) :
    hitMap s x b i ≤ g.rank q - g.right.card := by
  have hi : wire b.val (g.left.card + i.val) < g.rank q := by
    rw [g.rank_rest (Nat.zero_le q)]
    exact image_lt _ (Nat.add_lt_add_left i.isLt _)
  dsimp only [hitMap]
  split <;> omega


theorem Linked.oldRow {a b : Live s x} {τ : (colors x).Names}
    (e : Linked x τ a.val b.val) : oldRow s x a = oldRow s x b := by
  funext i
  apply Nat.add_left_cancel (n := g.right.card)
  change wire a.val = _ at e
  rw [oldRow_eq,oldRow_eq,e,Function.comp_apply,image_ge]
  rw [← oldRow_eq s x b i]
  exact (length x (Nat.zero_le q)).symm.le.trans (Nat.le_add_right _ _)

theorem Linked.hits {a b : Live s x} {τ : (colors x).Names}
    (e : Linked x τ a.val b.val) : hitMap s x a = hitMap s x b := by
  funext i
  change wire a.val = _ at e
  simp only [hitMap,e,Function.comp_apply]
  by_cases low : wire b.val (g.left.card + i.val) < g.right.card
  · have t := length x (Nat.zero_le q)
    rw [if_pos low,if_pos ((image_lt _ (low.trans_eq t)).trans_eq t.symm)]
  · rw [image_ge _ ((length x (Nat.zero_le q)).symm.le.trans (le_of_not_gt low))]

theorem match_injective :
    Function.Injective (fun b : Live s x => (oldRow s x b,oldSlot s x b,hitMap s x b)) := by
  intro a b eq
  obtain ⟨rows,tmp⟩ := Prod.mk.inj eq
  obtain ⟨cols,hits⟩ := Prod.mk.inj tmp
  apply Subtype.ext
  apply wire_injective
  funext t
  by_cases low : t < (chain x 0).card
  · rw [(assignment_frame s x _ a.property).fixed _ low,(assignment_frame s x _ b.property).fixed _ low]
  by_cases early : t < g.left.card
  · let i : Fin (rowCount x) := ⟨t-(chain x 0).card,by unfold rowCount; omega⟩
    have e : t = (chain x 0).card + i.val := (Nat.add_sub_of_le (le_of_not_gt low)).symm
    rw [e,← oldRow_eq s x a i,← oldRow_eq s x b i,rows]
  by_cases high : t < g.rank 0 + g.rest q 0
  · by_cases lo : wire a.val t < g.right.card
    · have late : (chain x 0).card ≤ wire a.val t := by
        by_contra! bad
        have u := (assignment_frame s x _ a.property).fixed _ bad
        have e : wire a.val t = t := image_injective (Young.Cut.base a.val) u
        omega
      let i : Fin (left x 0) := ⟨wire a.val t-(chain x 0).card,by unfold left; omega⟩
      have ei : (chain x 0).card + i.val = wire a.val t := Nat.add_sub_of_le late
      have e : preimage a.val (wire a.val t) = preimage b.val (wire a.val t) := by
        rw [← ei,← oldSlot_eq s x a i,← oldSlot_eq s x b i,cols]
      rw [preimage_wire] at e
      exact (wire_preimage b.val _).symm.trans (congrArg (wire b.val) e.symm)
    · change t < g.left.card + _ at high
      let i : Fin (g.rest q 0) := ⟨t - g.left.card,by omega⟩
      have e : g.left.card + i.val = t := Nat.add_sub_of_le (le_of_not_gt early)
      have he := congrFun hits i
      simp only [hitMap,e] at he
      split_ifs at he; omega
  exact (image_ge _ (le_of_not_gt high)).trans (image_ge _ (le_of_not_gt high)).symm

end Fourier.RectangleSchedule.Geometry.Inbound
