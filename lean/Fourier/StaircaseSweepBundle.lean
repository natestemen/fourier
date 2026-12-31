import Fourier.StaircaseSweepLines

/-!
# One contracted rectangle for a whole pair of bands

The shape on each side prescribes every run length. One linear
compression precedes all mixed cells in this rectangle. One expansion
at the end restores the ordinary chains. No sweep in its interior
touches those ordinary labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid
open Young Young.StripSeed Young.Cut.Panel Strip Contents Contents.Reading

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (c : Bool)

def runs := lineCount (sign d c) (A c)
def boundary (i : ℕ) := W.legRank Y c (offset (sign d c) (A c).val i)

theorem boundary_mono : Monotone (W.boundary Y A d c) :=
  (W.leg_mono Y c).comp (line_mono (sign d c) (A c))

theorem boundary_end : W.boundary Y A d c (W.runs A d c) = W.top Y := by
  rw [boundary,runs,line_end,W.leg_top]

def degree (i : ℕ) := W.boundary Y A d c (i+1) - W.boundary Y A d c i

def bundle : Geometry where
  left := (W.place.active Y).left
  right := (W.place.active Y).right
  capacity
    | .row i => W.degree Y A d false i
    | .col i => W.degree Y A d true i
  sign
    | .row _ => sign d false
    | .col _ => sign d true

theorem mixed : (W.bundle Y A d).Opposite (W.runs A d false) (W.runs A d true) :=
  fun _ _ _ _ => rfl

theorem row_rank (i : ℕ) :
    rowRank (W.bundle Y A d) i = W.boundary Y A d false i := by
  induction i with
  | zero =>
    change _ = rowRank (W.place.active Y) (offset _ _ 0)
    rw [show offset (sign d false) (A false).val 0 = 0 by simp [offset]]
    rfl
  | succ i ih =>
    rw [rowRank,ih]
    exact Nat.add_sub_of_le (W.boundary_mono Y A d false (Nat.le_succ i))

theorem col_rank (i : ℕ) :
    (W.bundle Y A d).rank i = W.boundary Y A d true i := by
  induction i with
  | zero =>
    change _ = (W.place.active Y).rank (offset _ _ 0)
    rw [show offset (sign d true) (A true).val 0 = 0 by simp [offset]]
    rfl
  | succ i ih =>
    rw [Geometry.rank,ih]
    exact Nat.add_sub_of_le (W.boundary_mono Y A d true (Nat.le_succ i))

theorem bundle_top : (W.bundle Y A d).rank (W.runs A d true) = W.top Y :=
  (W.col_rank Y A d _).trans (W.boundary_end Y A d true)

theorem bundle_balance : (W.bundle Y A d).rank (W.runs A d true) =
    rowRank (W.bundle Y A d) (W.runs A d false) := by
  rw [W.bundle_top,W.row_rank,W.boundary_end]

variable {A d} (T : Fill (W.place.active Y).right) (U : Fill (W.place.active Y).left)
    {v : W.Source s} (ok : W.AllLines A s d v)

private theorem outside_fiber (l : Label (W.top Y)) (h : ¬ (Extends T l.2.1 ∧ Extends U l.2.2)) :
    W.restrictedWord Y T U v l = 0 :=
  by_contra fun nz => h (Slice.based (W.balance Y) (W.thin Y) T U
    (W.outgoing Y (W.ordinary s v)) l nz)

include ok in
theorem rows_signed (t : ℕ) (i j : Fin (W.top Y))
    (lo : W.boundary Y A d false t ≤ i.val) (hi : j.val < W.boundary Y A d false (t+1))
    (lt : i.val < j.val) :
    Young.Cut.left (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((sign d false).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨B,X,Z⟩ := l
  let y := fun R : Tableau B => W.restrictedWord Y T U v ⟨B,R,Z⟩
  change (∑ R, ((representation _).rep B (Equiv.swap i j) X R : ℂ) * y R) =
    ((sign d false).phase : ℂ) * y X
  by_cases hz : Extends U Z
  · refine (W.rowFiber Y T hz).line_action ok t y ?_ ?_ i j lo hi lt X
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) R.property hz _
    · intro R ne
      exact W.outside_fiber Y T U _ (fun h => ne h.1)
  · have zero (R : Tableau B) : y R = 0 := W.outside_fiber Y T U _ (fun h => hz h.2)
    simp [zero]

include ok in
theorem cols_signed (t : ℕ) (i j : Fin (W.top Y))
    (lo : W.boundary Y A d true t ≤ i.val) (hi : j.val < W.boundary Y A d true (t+1))
    (lt : i.val < j.val) :
    Young.Cut.right (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((sign d true).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨B,X,Z⟩ := l
  let y := fun R : Tableau B => W.restrictedWord Y T U v ⟨B,X,R⟩
  change (∑ R, ((representation _).rep B (Equiv.swap i j) Z R : ℂ) * y R) =
    ((sign d true).phase : ℂ) * y Z
  by_cases hx : Extends T X
  · refine (W.colFiber Y U hx).line_action ok t y ?_ ?_ i j lo hi lt Z
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) hx R.property _
    · intro R ne
      exact W.outside_fiber Y T U _ (fun h => ne h.2)
  · have zero (R : Tableau B) : y R = 0 := W.outside_fiber Y T U _ (fun h => hx h.1)
    simp [zero]

private theorem support_at {g : Geometry} {r q N : ℕ} (e : g.rank q = N)
    (T : Fill g.right) (U : Fill g.left) (v : Label N → ℂ)
    (base : ∀ l, v l ≠ 0 → Extends T l.2.1 ∧ Extends U l.2.2)
    (rows : ∀ a < r, ∀ i j : Fin N, rowRank g a ≤ i.val → j.val < rowRank g (a+1) →
      i.val+1 = j.val → Young.Cut.left (Equiv.swap i j) v = ((g.sign (.row a)).phase : ℂ) • v)
    (cols : ∀ a < q, ∀ i j : Fin N, g.rank a ≤ i.val → j.val < g.rank (a+1) →
      i.val+1 = j.val → Young.Cut.right (Equiv.swap i j) v = ((g.sign (.col a)).phase : ℂ) • v) :
    EndSpace.Supported g r q T U (e.symm ▸ v : Label (g.rank q) → ℂ) := by
  subst N
  exact ⟨base,rows,cols⟩

include ok in
theorem bundle_supported : EndSpace.Supported (W.bundle Y A d)
    (W.runs A d false) (W.runs A d true) T U
    ((W.bundle_top Y A d).symm ▸ W.restrictedWord Y T U v :
      Label ((W.bundle Y A d).rank (W.runs A d true)) → ℂ) := by
  refine support_at (W.bundle_top Y A d) T U (W.restrictedWord Y T U v)
    (Slice.based (W.balance Y) (W.thin Y) T U _) ?_ ?_
  · intro t _ i j lo hi adj
    rw [W.row_rank] at lo hi
    exact W.rows_signed Y T U ok t i j lo hi (by omega)
  · intro t _ i j lo hi adj
    rw [W.col_rank] at lo hi
    exact W.cols_signed Y T U ok t i j lo hi (by omega)

def process (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends) :=
  (Slice.run (W.place.signs Y) (W.mixed Y A d) rfl (W.bundle_top Y A d) z).comp (W.readInput Y)

include ok in
theorem process_eq (z : (W.place.active Y).Ends) :
    W.process Y A d z v = W.outgoing Y (W.ordinary s v) :=
  Slice.run_target (W.place.signs Y) (W.mixed Y A d) rfl (W.bundle_top Y A d) z.1 z.2
    (W.balance Y) (W.thin Y) (W.bundle_balance Y A d)
    (W.incoming Y v) (W.outgoing Y (W.ordinary s v)) (W.restricted Y v)
    (W.bundle_supported Y z.1 z.2 ok)

def bundled (A : W.Shapes) (s d : Orientation) : W.Source s →ₗ[ℂ] W.Target s where
  toFun v y :=
    let D := W.assignment y
    W.process D A d (W.roots D) v (W.place.innerEnd D)
  map_add' f g := by
    funext y
    exact congrFun (map_add (W.process (W.assignment y) A d _) f g) _
  map_smul' z f := by
    funext y
    exact congrFun (map_smul (W.process (W.assignment y) A d _) z f) _

include ok in
theorem bundled_eq : W.bundled A s d v = W.ordinary s v := by
  funext y
  let D := W.assignment y
  change W.process D A d (W.roots D) v (W.place.innerEnd D) = _
  rw [W.process_eq D ok,outgoing,Function.comp_apply,Function.comp_apply,Slice.Place.fill_end]
  exact congrArg (W.ordinary s v) ((reindexCut s W.end_frame rfl).apply_symm_apply y)

end Fourier.Staircase.Sweep.Tile
