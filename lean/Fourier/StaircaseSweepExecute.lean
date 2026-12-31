import Fourier.StaircaseSweepPlan
import Fourier.StaircaseSweepCompressed

/-!
# Products of the mixed cells over arbitrary legal regions

The physical map consists of pending-table permutations and one
contracted crossing per meeting. The signed hypothesis is checked on
the transported input after each actual prefix, simultaneously for all
runs. Only the two endpoint formulas mention the ordinary sweep.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open Strip Young

variable {n : ℕ} {a f : Frontier} {cs ds : List Cell} {R : Partition n}
    {s d : Orientation}

def Partition.Signed (R : Partition n) (d : Orientation) (v : GroupN n → ℂ) : Prop :=
  ∀ c X, R.has c X → ∀ g, (axis c).translate (X.slots.perm g) v =
    ((sign d c).character g : ℂ) • v

theorem character_iff (s d : Orientation) (av : Reachable n a cs) (v : GroupN n → ℂ)
    (c : Bool) (X : Run n) :
    Character s d c X av (anyCut s av v) ↔
      ∀ g, (axis c).translate (X.slots.perm g) v = ((sign d c).character g : ℂ) • v := by
  unfold Character
  apply forall_congr'
  intro g
  rw [Slots.anyCarrier_at,← map_smul,(anyCut s av).injective.eq_iff]

theorem signed_iff (R : Partition n) (s d : Orientation) (av : Reachable n a cs)
    (v : GroupN n → ℂ) :
    (∀ c X, R.has c X → Character s d c X av (anyCut s av v)) ↔ R.Signed d v := by
  simp only [character_iff,Partition.Signed]

theorem relist (av : Reachable n a cs) (fv : Reachable n a ds) (e : cs.Perm ds)
    (v : GroupN n → ℂ) :
    wire s a e (anyCut s av v) = anyCut s fv v :=
  (anyCut_relist s av e v).symm

theorem crosses (W : Tile n) (row : R.has false W.rows) (col : R.has true W.cols)
    {v : GroupN n → ℂ} (ok : R.Signed d v) :
    W.compressed s d (anyCut s W.reach v) = anyCut s W.finish v := by
  have h : W.Signed s d (anyCut s W.reach v) := by
    intro c
    apply (character_iff _ _ _ _ _ _).mpr
    cases c
    · exact ok false W.rows row
    · exact ok true W.cols col
  rw [W.compressed_eq h]
  exact transfer_apply s W.reach W.route (List.Perm.refl _) v

namespace Plan

def execute (s d : Orientation) :
    {a : Frontier} → {cs : List Cell} → Plan R f ds a cs →
      Space s a cs →ₗ[ℂ] Space s f ds
  | _,_,.done e => (wire s f e).toLinearMap
  | _,_,.next W _ _ _ order tail =>
    (tail.execute s d).comp ((W.compressed s d).comp (wire s W.entry order).toLinearMap)

theorem correct (P : Plan R f ds a cs) (av : Reachable n a cs) (fv : Reachable n f ds)
    {v : GroupN n → ℂ} (ok : R.Signed d v) :
    P.execute s d (anyCut s av v) = anyCut s fv v := by
  induction P with
  | done e => exact relist av fv e v
  | next W row col busy order tail ih =>
    simp only [execute,LinearMap.comp_apply,LinearEquiv.coe_coe]
    rw [relist av W.reach order v,crosses W row col ok]
    exact ih W.finish

theorem on_input (P : Plan R f ds a cs) (av : Reachable n a cs) (fv : Reachable n f ds)
    {z : Space s a cs} (ok : ∀ c X, R.has c X → Character s d c X av z) :
    P.execute s d z = anyCut s fv ((anyCut s av).symm z) := by
  obtain ⟨v,rfl⟩ := (anyCut s av).surjective z
  rw [LinearEquiv.symm_apply_apply]
  exact P.correct av fv ((signed_iff R s d av v).mp ok)

end Plan
end Fourier.Staircase.Sweep
