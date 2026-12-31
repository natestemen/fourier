import Fourier.StaircaseSweepLegs

/-!
# A single signed cell replaces a whole singleton rectangle

Only the incident table and the retained slots enter the open crossing.
Each output coordinate chooses its actual exterior assignment. The two
auxiliary fillings are immaterial by the signed restriction proof.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Young Young.StripSeed Young.Cut.Panel Strip Contents

variable {n : ℕ} {s d : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (T : Fill (W.place.active Y).right) (U : Fill (W.place.active Y).left)
    {v : W.Source s} (ok : W.Signed s d v)

def restrictedWord (v : W.Source s) :=
  Slice.output (W.balance Y) (W.thin Y) T U (W.outgoing Y (W.ordinary s v))

include ok in
theorem row_sign (i j : Fin (W.top Y)) (lo : W.legRank Y false 0 ≤ i.val)
    (lt : i.val < j.val) :
    Young.Cut.left (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((sign d false).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨A,X,Z⟩ := l
  let y := fun R : Tableau A => W.restrictedWord Y T U v ⟨A,R,Z⟩
  change (∑ R, ((representation _).rep A (Equiv.swap i j) X R : ℂ) * y R) =
    ((sign d false).phase : ℂ) * y X
  by_cases hz : Extends U Z
  · refine (W.rowFiber Y T hz).swap_action ok y ?_ ?_ i j lo
      (j.isLt.trans_eq (W.leg_top Y false).symm) lt X
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) R.property hz _
    · intro R ne
      exact by_contra fun nz => ne ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing Y (W.ordinary s v)) ⟨A,R,Z⟩ nz).1)
  · have zero (R : Tableau A) : y R = 0 := by
      exact by_contra fun nz => hz ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing Y (W.ordinary s v)) ⟨A,R,Z⟩ nz).2)
    simp [zero]

include ok in
theorem col_sign (i j : Fin (W.top Y)) (lo : W.legRank Y true 0 ≤ i.val)
    (lt : i.val < j.val) :
    Young.Cut.right (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((sign d true).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨A,X,Z⟩ := l
  let y := fun R : Tableau A => W.restrictedWord Y T U v ⟨A,X,R⟩
  change (∑ R, ((representation _).rep A (Equiv.swap i j) Z R : ℂ) * y R) =
    ((sign d true).phase : ℂ) * y Z
  by_cases hx : Extends T X
  · refine (W.colFiber Y U hx).swap_action ok y ?_ ?_ i j lo
      (j.isLt.trans_eq (W.leg_top Y true).symm) lt Z
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) hx R.property _
    · intro R ne
      exact by_contra fun nz => ne ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing Y (W.ordinary s v)) ⟨A,X,R⟩ nz).2)
  · have zero (R : Tableau A) : y R = 0 := by
      exact by_contra fun nz => hx ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing Y (W.ordinary s v)) ⟨A,X,R⟩ nz).1)
    simp [zero]

private theorem rebase {g : Geometry} {N : ℕ} (e : g.rank 1 = N)
    (T : Fill g.right) (U : Fill g.left) (v : Label N → ℂ)
    (base : ∀ l, v l ≠ 0 → Extends T l.2.1 ∧ Extends U l.2.2)
    (rows : ∀ i j : Fin N, rowRank g 0 ≤ i.val →
      i.val < j.val → Young.Cut.left (Equiv.swap i j) v = ((g.sign (.row 0)).phase : ℂ) • v)
    (cols : ∀ i j : Fin N, g.rank 0 ≤ i.val →
      i.val < j.val → Young.Cut.right (Equiv.swap i j) v = ((g.sign (.col 0)).phase : ℂ) • v) :
    EndSpace.Supported g 1 1 T U (e.symm ▸ v : Label (g.rank 1) → ℂ) := by
  subst N
  refine ⟨base,?_,?_⟩
  · intro a ha i j lo _ adj
    obtain rfl : a = 0 := by omega
    exact rows i j lo (by omega)
  · intro a ha i j lo _ adj
    obtain rfl : a = 0 := by omega
    exact cols i j lo (by omega)

include ok in
theorem supported : EndSpace.Supported (W.contracted Y d) 1 1 T U
    ((W.apex Y d).symm ▸ W.restrictedWord Y T U v : Label ((W.contracted Y d).rank 1) → ℂ) :=
  rebase (W.apex Y d) T U (W.restrictedWord Y T U v)
    (Slice.based (W.balance Y) (W.thin Y) T U _) (W.row_sign Y T U ok) (W.col_sign Y T U ok)

def readInput : W.Source s →ₗ[ℂ] (W.place.active Y).OpenInput W.rows.size W.cols.size → ℂ where
  toFun := W.incoming Y
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def roots : (W.place.active Y).Ends :=
  ⟨Classical.choice (tableau_nonempty _),Classical.choice (tableau_nonempty _)⟩

def grouped (d : Orientation) (z : (W.place.active Y).Ends) :=
  (Slice.run (W.place.signs Y) (W.opposite Y d) rfl (W.apex Y d) z).comp (W.readInput Y)

include ok in
theorem grouped_eq (z : (W.place.active Y).Ends) :
    W.grouped Y d z v = W.outgoing Y (W.ordinary s v) :=
  Slice.run_target (W.place.signs Y) (W.opposite Y d) rfl (W.apex Y d) z.1 z.2
    (W.balance Y) (W.thin Y) ((W.apex Y d).trans (W.reverse_apex Y d).symm)
    (W.incoming Y v) (W.outgoing Y (W.ordinary s v)) (W.restricted Y v)
    (W.supported Y z.1 z.2 ok)

def assignment (y : W.LabelAt s) : W.place.Exit s :=
  (reindexCut s W.end_frame (rfl : W.rest = W.rest)).symm y

def compressed (s d : Orientation) : W.Source s →ₗ[ℂ] W.Target s where
  toFun v y :=
    let D := W.assignment y
    W.grouped D d (W.roots D) v (W.place.innerEnd D)
  map_add' f g := by
    funext y
    exact congrFun (map_add (W.grouped (W.assignment y) d _) f g) _
  map_smul' c f := by
    funext y
    exact congrFun (map_smul (W.grouped (W.assignment y) d _) c f) _

include ok in
theorem compressed_eq : W.compressed s d v = W.ordinary s v := by
  funext y
  let D := W.assignment y
  change W.grouped D d (W.roots D) v (W.place.innerEnd D) = _
  rw [W.grouped_eq D ok,outgoing,Function.comp_apply,Function.comp_apply,Slice.Place.fill_end]
  exact congrArg (W.ordinary s v) ((reindexCut s W.end_frame rfl).apply_symm_apply y)

end Fourier.Staircase.Sweep.Tile
