import Fourier.StaircaseSweepExpand
import Fourier.StaircaseSweepImage

/-!
# No norm loss on exit, including the zero-rank and empty-strip sectors
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Contents Young Young.StripSeed Strip

private theorem outside {g : Geometry} {r q N : ℕ} (e : g.rank q = N) (z : g.Ends)
    (f : g.OpenOutput r q → ℂ) (l : Label N)
    (h : ¬(Extends z.1 l.2.1 ∧ Extends z.2 l.2.2)) :
    (Slice.moveLabel e.symm).symm (boundaryOutput (Slice.pin z f)) l = 0 := by
  subst N
  change ∑ p, (Slice.pin z f p) * endProfile p l = 0
  apply Finset.sum_eq_zero
  rintro ⟨w,y⟩ _
  by_cases eq : w = z
  · subst w
    exact mul_eq_zero_of_right _ (by_contra fun ne => h (Slice.end_based _ _ ne))
  · simp [Slice.pin,eq]

private theorem leave_inner {g : Geometry} {r q N : ℕ} (e : g.rank q = N) (z : g.Ends)
    (v w : g.OpenOutput r q → ℂ) :
    (∑ l, conj ((Slice.moveLabel e.symm).symm (boundaryOutput (Slice.pin z v)) l) *
      (Slice.moveLabel e.symm).symm (boundaryOutput (Slice.pin z w)) l) =
        ∑ y, conj (v y) * w y := by
  subst N
  apply (exit_inner (Slice.pin z v) (Slice.pin z w)).trans
  rw [Fintype.sum_prod_type,Fintype.sum_eq_single z]
  · simp [Slice.pin]
  · intro u ne
    simp [Slice.pin,ne]

namespace Tile
variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (z : (W.place.active Y).Ends)

theorem print_word {B : Shape (W.top Y)} {T U : Tableau B}
    (a : Extends z.1 T) (b : Extends z.2 U) :
    W.printLabel Y z (Slice.word (W.balance Y) (W.thin Y) a b) = ⟨B,T,U⟩ := by
  let y := Slice.word (W.balance Y) (W.thin Y) a b
  have h := (W.printLabel_at Y z y).2.symm.trans (Slice.delta (W.balance Y) (W.thin Y) a b)
  have p := congrFun h (W.printLabel Y z y)
  rw [Pi.single_eq_same] at p
  exact of_not_not fun ne => one_ne_zero (p.trans (Pi.single_eq_of_ne ne _))

theorem output_preserved (f : W.Crossed Y A d → ℂ) :
    boundaryOutput (Slice.pin z (W.expand Y A d z f)) =
      (Slice.moveLabel (W.bundle_top Y A d).symm).symm (boundaryOutput (Slice.pin z f)) := by
  funext l
  obtain ⟨B,T,U⟩ := l
  rw [Slice.pinned (W.balance Y) (W.thin Y)]
  by_cases e : Extends z.1 T ∧ Extends z.2 U
  · rw [Slice.output_at (W.balance Y) (W.thin Y) e.1 e.2,W.expand_at,W.print_word]
  · have h := outside (g := W.bundle Y A d) (W.bundle_top Y A d) z f ⟨B,T,U⟩ e
    exact (by_contra fun ne => e (Slice.based (W.balance Y) (W.thin Y) _ _ _ _ ne) :
      Slice.output _ _ _ _ _ _ = 0).trans h.symm

theorem expand_inner (v w : W.Crossed Y A d → ℂ) :
    (∑ y, conj (W.expand Y A d z v y) * W.expand Y A d z w y) =
      ∑ c, conj (v c) * w c := by
  refine (leave_inner (g := W.place.active Y) rfl z
    (W.expand Y A d z v) (W.expand Y A d z w)).symm.trans ?_
  simp only [W.output_preserved]
  exact leave_inner (g := W.bundle Y A d) (W.bundle_top Y A d) z v w

theorem process_norm {v : W.Source s} (ok : W.AllLines A s d v) :
    (∑ y, conj (W.process Y A d z v y) * W.process Y A d z v y) =
      ∑ x, conj (W.incoming Y v x) * W.incoming Y v x := by
  rw [W.stages,W.expand_inner,rectangle_unitary,W.launch_norm Y ok]

end Tile
end Fourier.Staircase.Sweep
