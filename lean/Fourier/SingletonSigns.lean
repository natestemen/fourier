import Fourier.SingletonLegs

/-!
# The exact output signs of a restricted grid window

For each fixed exterior assignment the complete physical output, read
as two Young tableaux with fixed old prefixes, has the prescribed row
and column characters in every contracted run. This is the support
condition used by the open signed encoder.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Edge Geometry Young Strip Contents Young.StripSeed Young.Cut.Panel Layout

variable {n b a : ℕ} {s : Orientation} (W : Window n b) (Y : W.place.Exit s)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true) (sch : Schedule b)
    (hr : W.file (W.key false) = some zR) (hc : W.file (W.key true) = some zC)
    (T : Fill (W.place.active Y).right) (U : Fill (W.place.active Y).left)
    {v : W.Source s} (hv : W.Signed s v)

def restrictedWord (v : W.Source s) :=
  Slice.output (W.balance Y) (W.thin Y) T U (W.outgoing s Y (W.ordinary s v))

include sch hr hv in
theorem row_sign (ha : a < W.runs false) (i j : Fin (W.top Y))
    (lo : W.runRank false Y zR a ≤ i.val) (hi : j.val < W.runRank false Y zR (a+1))
    (lt : i.val < j.val) :
    Young.Cut.left (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((W.orient false).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨A,X,Z⟩ := l
  let y := fun R : Tableau A => W.restrictedWord Y T U v ⟨A,R,Z⟩
  change (∑ R, ((representation _).rep A (Equiv.swap i j) X R : ℂ) * y R) =
    ((W.orient false).phase : ℂ) * y X
  by_cases hz : Extends U Z
  · refine (W.rowLeg Y T hz).run_action sch zR hr hv y ?_ ?_ ha i j lo hi lt X
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) R.property hz _
    · intro R ne
      exact by_contra fun nz => ne ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing s Y (W.ordinary s v)) ⟨A,R,Z⟩ nz).1)
  · have zero (R : Tableau A) : y R = 0 := by
      exact by_contra fun nz => hz ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing s Y (W.ordinary s v)) ⟨A,R,Z⟩ nz).2)
    simp [zero]

include sch hc hv in
theorem col_sign (ha : a < W.runs true) (i j : Fin (W.top Y))
    (lo : W.runRank true Y zC a ≤ i.val) (hi : j.val < W.runRank true Y zC (a+1))
    (lt : i.val < j.val) :
    Young.Cut.right (Equiv.swap i j) (W.restrictedWord Y T U v) =
      ((W.orient true).phase : ℂ) • W.restrictedWord Y T U v := by
  funext l
  obtain ⟨A,X,Z⟩ := l
  let y := fun R : Tableau A => W.restrictedWord Y T U v ⟨A,X,R⟩
  change (∑ R, ((representation _).rep A (Equiv.swap i j) Z R : ℂ) * y R) =
    ((W.orient true).phase : ℂ) * y Z
  by_cases hx : Extends T X
  · refine (W.colLeg Y U hx).run_action sch zC hc hv y ?_ ?_ ha i j lo hi lt Z
    · intro R
      exact Slice.output_at (W.balance Y) (W.thin Y) hx R.property _
    · intro R ne
      exact by_contra fun nz => ne ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing s Y (W.ordinary s v)) ⟨A,X,R⟩ nz).2)
  · have zero (R : Tableau A) : y R = 0 := by
      exact by_contra fun nz => hx ((Slice.based (W.balance Y) (W.thin Y) T U
        (W.outgoing s Y (W.ordinary s v)) ⟨A,X,R⟩ nz).1)
    simp [zero]

private theorem rebase {g : Geometry} {r q N : ℕ} (e : g.rank q = N)
    (T : Fill g.right) (U : Fill g.left) (v : Label N → ℂ)
    (base : ∀ l, v l ≠ 0 → Extends T l.2.1 ∧ Extends U l.2.2)
    (rows : ∀ a < r, ∀ i j : Fin N, rowRank g a ≤ i.val → j.val < rowRank g (a+1) →
      i.val+1 = j.val → Young.Cut.left (Equiv.swap i j) v = ((g.sign (row a)).phase : ℂ) • v)
    (cols : ∀ a < q, ∀ i j : Fin N, g.rank a ≤ i.val → j.val < g.rank (a+1) →
      i.val+1 = j.val → Young.Cut.right (Equiv.swap i j) v = ((g.sign (col a)).phase : ℂ) • v) :
    EndSpace.Supported g r q T U (e.symm ▸ v : Label (g.rank q) → ℂ) := by
  subst N
  exact ⟨base,rows,cols⟩

include hr hc hv in
theorem output_supported :
    EndSpace.Supported (W.contracted Y zR zC) (W.runs false) (W.runs true) T U
      ((W.contracted_top Y zR zC sch hc).symm ▸
        Slice.output (W.balance Y) (W.thin Y) T U (W.outgoing s Y (W.ordinary s v)) :
          Label ((W.contracted Y zR zC).rank (W.runs true)) → ℂ) := by
  refine rebase (W.contracted_top Y zR zC sch hc) T U
    (Slice.output (W.balance Y) (W.thin Y) T U (W.outgoing s Y (W.ordinary s v)))
    (Slice.based (W.balance Y) (W.thin Y) T U _) ?_ ?_
  · intro a ha i j lo hi adj
    rw [W.contracted_rows Y zR zC sch hr] at lo hi
    exact W.row_sign Y zR sch hr T U hv ha i j lo hi (Nat.lt_of_succ_le adj.le)
  · intro a ha i j lo hi adj
    rw [W.contracted_cols Y zR zC sch hc] at lo hi
    exact W.col_sign Y zC sch hc T U hv ha i j lo hi (Nat.lt_of_succ_le adj.le)

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
