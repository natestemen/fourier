import Fourier.PrimaryScoreMove

/-!
# Composing the active and pending permutations of successive columns

Use the position function, extended by the identity beyond its finite
domain, to avoid casts between the ranks of the two rectangles. The
action is unique and the identity for one column composes by ordinary
composition of the two wire maps.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Young Young.Cut Young.Cut.Panel Geometry
variable {N M D n k m l n' k' m' l' a b u v : ℕ}

def Motion (P : Plan N) (Q : Plan M) (x : Mask m k) (y : Mask n l) : Prop :=
  ∀ t, wire y (image Q.perm t) = image P.perm (wire x t)

namespace Motion
variable {P : Plan N} {Q : Plan M} {R : Plan D}
    {x : Mask m k} {y : Mask n l} {z : Mask m' k'} {w : Mask n' l'}

theorem unique (h : Motion P Q x y) {y' : Mask n l} (h' : Motion P Q x y') : y = y' := by
  apply wire_injective
  funext i
  obtain ⟨t,rfl⟩ := image_surjective Q.perm i
  exact (h t).trans (h' t).symm

theorem join (h : Motion P Q x y) (e : Motion Q R z w)
    {c : Mask a b} {d : Mask u v} (hc : wire c = wire x ∘ wire z)
    (hd : wire d = wire y ∘ wire w) : Motion P R c d := by
  intro t
  rw [hc,hd,Function.comp_apply,Function.comp_apply,e,h]

theorem act (P : Plan (m+k)) (x : Mask m k) :
    Motion P (P.onList (slot x)) x (move P.perm x) := by
  intro t
  rw [← Plan.rank_action]; exact wire_motion _ _ _

theorem finish (h : Motion P Q x y) (e : image P.perm = image R.perm) :
    Motion R Q x y := by intro i;rw [h,e]

end Motion

theorem same_image {P : Plan N} {Q : Plan M} (a : P.a = Q.a) (b : P.b = Q.b) (c : P.c = Q.c) :
    image P.perm = image Q.perm := by
  funext i
  have := P.fit
  have := Q.fit
  have := P.bc
  have := P.ab
  rw [image,image]
  split_ifs <;> simp only [Plan.at_slot,Plan.y,Plan.x] <;> split_ifs <;> omega

theorem motion_column {r : ℕ} {A : Series m r} {B : Series n r}
    {X : Series (m+k) r} {Y : Series (n+l) r} (Z : Plan r)
    {f : Mask m k → ℂ} {f' : Mask n l → ℂ}
    (hf : Scored A X f) (hf' : Scored B Y f')
    (em : m = n) (ek : k = l) {x : Mask m k} (nz : f x ≠ 0) :
    ∃ y : Mask n l, Motion (X.physical Z) (A.physical Z) x y ∧
      (X.Follows Y Z → f' y =
        (if A.Follows B Z then (-1 : ℂ)^crosses (A.physical Z) (X.physical Z) else 0) * f x) := by
  subst n l
  refine ⟨move (X.physical Z).perm x,?_,fun e => hf.routed hf' e nz⟩
  rw [← ((hf.support x).mp nz).plan Z]
  exact Motion.act _ _

end Fourier.RectangleSchedule.UnitGrid
