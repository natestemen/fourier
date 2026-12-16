import Fourier.PrimaryCorners
import Fourier.SecondaryAudit

/-!
# The rounded endpoint survives all secondary carrier operations

A shape projector commutes with the whole group, so it commutes
with every save, change of reading, and partial sequence of
stable exchanges. This includes the state at every ribbon input,
before the seed restore and before summing over the saved file.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut Young.Cut.Panel Secondary Secondary.Chunks Contents
open Contents.Reading.Bank Carrier.Circuit
variable {n v j a s : ℕ} {P : Plan n} {X : Type} {D : Action n X}
  {L : (X → ℂ) →ₗ[ℂ] X → ℂ} {z : X → ℂ}

theorem keep_layer (law : Law D) (cross : Across D D L) (fixed : L z = z)
    (a : ℕ) (w : Slot → ℕ) (xs ids : List Slot) (p q : Slot → Bool) :
    L (Seeds.layer (carriers D a w xs) p q ids z) = Seeds.layer (carriers D a w xs) p q ids z := by
  have e := Seeds.layer_across (carriers_law law a w xs) ids
    (E := carriers D a w xs) (fun i _ => cross.restrict (Secondary.embed n a w xs i)) p q z
  rw [fixed] at e
  exact e.symm

theorem keep_process (law : Law D) (cross : Across D D L) (fixed : L z = z)
    (A : Shapes P v j) (ids : List Slot) (a : ℕ) (xs : List Slot) (p : Slot → Bool)
    (stages : List Stage) : L (process D A ids a xs p stages z) = process D A ids a xs p stages z := by
  induction stages generalizing z xs p with
  | nil => exact fixed
  | cons t ts ih =>
    rw [process]
    apply ih
    rw [← cross,keep_layer law cross fixed]

theorem keep_call (law : Law D) (cross : Across D D L) (fixed : L z = z)
    (m : File P v j) (full : Full m) (s : ℕ) (prev : List Stage) (q : Slot → Bool)
    (ms : List Move) (c : Crossing) (before : List Move) :
    let A := savedShapes m full
    let u := c.before A D before (atMove D m full s prev q ms z)
    L u = u := by
  have save : L (store 0 (family P v D false) (keys j) z m) =
      store 0 (family P v D false) (keys j) z m := by
    have e := store_across 0 (laws (j := j) P v law false)
      (E := family P v D false) (fun i => cross.restrict (Benes.put _ (fit P v false i)))
      (keys j) z
    rw [fixed] at e
    exact congrFun e.symm m
  dsimp only [Crossing.before,atMove,reach]
  rw [← cross,← cross,keep_layer law cross (keep_process law cross save _ _ _ _ _ _)]

def project (n : ℕ) (A : YoungDiagram) : (Label n → ℂ) →ₗ[ℂ] Label n → ℂ where
  toFun z T := if T.1.val = A then z T else 0
  map_add' x y := by funext T; simp only [Pi.add_apply];split <;> simp
  map_smul' a x := by funext T; simp only [Pi.smul_apply,RingHom.id_apply];split <;> simp

theorem project_across (A : YoungDiagram) : Across (onLabel n) (onLabel n) (project n A) := by
  intro p z
  funext T
  change Young.Cut.left p (project n A z) T =
    if T.1.val = A then Young.Cut.left p z T else 0
  by_cases h : T.1.val = A <;> simp [Young.Cut.left,project,h]

theorem project_iff {A : YoungDiagram} {v : Label n → ℂ} :
    project n A v = v ↔ ∀ a, v a ≠ 0 → a.1.val = A := by
  constructor
  · intro eq a nz
    by_contra h
    exact nz ((congrFun eq.symm a).trans (if_neg h))
  · intro h
    funext a
    by_cases e : v a = 0
    · simp [project,e]
    · exact if_pos (h a e)

variable {k l : ℕ} {R : Type}

theorem sector (V : Series (n+k) l) (start : V.cut 0 = n) (names : Fin (n+k) → R)
    (z : SignedInduction.Path (n+k) → ℂ) (T : (V.colors start).Record names)
    (phase : ℂ) (m : File P v j) (full : Full m) (s : ℕ) (prev : List Stage)
    (q : Slot → Bool) (ms : List Move) (c : Crossing) (before : List Move) :
    let x := phase • (V.colors start).read names (V.seed (anchor (V.D 0)) z) T
    let u := c.before (savedShapes m full) (onLabel n) before
      (atMove (onLabel n) m full s prev q ms x)
    ∀ a, u a ≠ 0 → a.1.val = V.D 0 := by
  have e := project_iff.mpr (read_shape V start names z T)
  exact project_iff.mp (keep_call (onLabel_law n) (project_across (V.D 0))
    ((map_smul _ phase _).trans (congrArg (phase • ·) e)) m full s prev q ms c before)

end Fourier.Primary
