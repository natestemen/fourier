import Fourier.PrimaryAdmits
import Fourier.PrimaryShift

/-!
# Direct sum over the unchanged earlier tableau

The earlier filling labels a spectator block of the signed sector.
Restricting to it preserves all run characters. Evaluating the result
at an output tableau uses the single block read from that tableau.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Young.StripSeed Young.SignedInduction Contents
open Secondary Carrier.Circuit Strip RectangleSchedule.Geometry
variable {N a k c d : ℕ} {B : Shape N} {A : Shape d} {σ : Orientation}
    {u : Tableau B → ℂ} {xs : List ℕ}

def fixEarlier (T : Tableau A) (u : Tableau B → ℂ) (Y : Tableau B) :=
  if Extends T Y then u Y else 0

theorem fix_based (T : Tableau A) (u : Tableau B → ℂ) : Based T (fixEarlier T u) := by
  intro Y nz
  exact of_not_not fun e => nz (if_neg e)

theorem same_earlier (T : Tableau A) (fit : a+k ≤ N) (p : GroupN k) (lo : d ≤ a)
    (X Y : Tableau B) (nz : (representation N).rep B (Benes.put a fit p) X Y ≠ 0) :
    Extends T X ↔ Extends T Y := by
  have eq (i : Fin N) (j : Fin d) (e : i.val = j.val) : X.box i = Y.box i := by
    apply interval_preserves (band a N k fit) p X Y nz
    intro l he
    have : i.val = a + l.val := congrArg Fin.val he
    omega
  exact ⟨fun h i j e => (eq i j e).symm.trans (h i j e),
    fun h i j e => (eq i j e).trans (h i j e)⟩

theorem fix_action (T : Tableau A) (fit : a+k ≤ N) (p : GroupN k) (lo : d ≤ a)
    (u : Tableau B → ℂ) :
    young B (Benes.put a fit p) (fixEarlier T u) =
      fixEarlier T (young B (Benes.put a fit p) u) := by
  funext X
  change acts B _ _ X = fixEarlier T (acts B _ u) X
  rw [fixEarlier,acts,acts]
  by_cases e : Extends T X
  · rw [if_pos e]
    refine Finset.sum_congr rfl fun Y _ => ?_
    by_cases nz : (representation N).rep B (Benes.put a fit p) X Y = 0
    · simp [nz]
    rw [fixEarlier,if_pos ((same_earlier T fit p lo X Y nz).mp e)]
  · rw [if_neg e]
    refine Finset.sum_eq_zero fun Y _ => ?_
    by_cases nz : (representation N).rep B (Benes.put a fit p) X Y = 0
    · simp [nz]
    rw [fixEarlier,if_neg (mt (same_earlier T fit p lo X Y nz).mpr e),mul_zero]

theorem Chain.fixed (T : Tableau A) (lo : d ≤ a)
    (h : Chain (young B) σ u a xs c) :
    Chain (young B) σ (fixEarlier T u) a xs c := by
  induction h with
  | nil => exact .nil _
  | cons head _ ih =>
    obtain ⟨fit,s⟩ := head
    refine .cons ⟨fit,fun p => ?_⟩ (ih (lo.trans (Nat.le_add_right _ _)))
    rw [fix_action T fit p lo,s]
    funext Y
    simp only [fixEarlier,Pi.smul_apply]
    split <;> simp

theorem moved_based (T : Tableau A) (P : Plan N) (lo : d ≤ P.a) (base : Based T u) :
    Based T (young B P.perm u) := by
  intro X nz
  change acts B P.perm u X ≠ 0 at nz
  obtain ⟨Y,_,h⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  exact (same_earlier T (Benes.width_fit P) _ lo X Y
    (Complex.ofReal_ne_zero.mp (left_ne_zero_of_mul h))).mpr (base _ (right_ne_zero_of_mul h))

def normalize (T : Tableau A) : Fill A.val := by
  obtain ⟨D,rfl⟩ := A
  exact T

theorem normalize_iff (T : Tableau A) (Y : Tableau B) : Extends (normalize T) Y ↔ Extends T Y := by
  obtain ⟨D,rfl⟩ := A
  rfl

theorem read_earlier (P : Plan N) (Y : Tableau B) (u : Tableau B → ℂ)
    (le : P.a ≤ N) :
    let T := take Y le
    young B P.perm (fixEarlier (normalize T.2) u) Y = young B P.perm u Y := by
  intro T
  have h : Extends (normalize T.2) Y := (normalize_iff _ _).mpr (take_extends Y le)
  have size : T.1.val.card = P.a := T.1.property
  have f := fix_action (normalize T.2) (Benes.width_fit P)
    (Young.Cut.exchange P.x P.y) size.le u
  exact (congrFun f Y).trans (if_pos h)

end Fourier.Primary
