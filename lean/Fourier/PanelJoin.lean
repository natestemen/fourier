import Fourier.PanelImage

/-!
# Joining a destination chain to an unchanged virtual chain

The two chains meet at the original common endpoint and determine
an actual final seam in the exchanged rectangle. The zero-row and
zero-column cases require no auxiliary empty strips.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)

abbrev Fixed (h : Geometry) := {y : h.Seam r q q // ∀ j ≤ q, y.shape j = x.shape j}

variable (E : Exchanged g h Z q) (base : h.left = g.left)
  (signs : ∀ j < q, h.sign (col j) = g.sign (col j))
  {F : ℕ → YoungDiagram} (ok : Profile h r x.virtualSeries.top F)

def joined (F : ℕ → YoungDiagram) (j : ℕ) :=
  if j < q then x.shape j else F (q+r-j)

include ok in
theorem joined_col (j : ℕ) (hj : j ≤ q) : x.joined F j = x.shape j := by
  rcases hj.eq_or_lt with eq|lt
  · subst j
    rw [joined,if_neg (lt_irrefl _),Nat.add_sub_cancel_left,ok.tip]
    rfl
  · rw [joined,if_pos lt]

theorem joined_row (F : ℕ → YoungDiagram) (i : ℕ) (hi : i ≤ r) :
    x.joined F (r-i+q) = F i := by
  rw [joined,if_neg (by omega),show q+r-(r-i+q) = i by omega]

private theorem earlier (r : ℕ) (i : ℕ) (hi : i < q) :
    (seam r q q)[i]? = some (col i) := by
  rw [seam,List.getElem?_append_left (by simp [cols,rows];omega),
    List.getElem?_append_left (by simp [cols,hi])]
  simp [cols,hi]

def join (E : Exchanged g h Z q) (base : h.left = g.left)
    (signs : ∀ j < q, h.sign (col j) = g.sign (col j))
    (ok : Profile h r x.virtualSeries.top F) : x.Fixed h := by
  refine ⟨⟨x.bits,x.joined F,?_,?_,?_⟩,x.joined_col ok⟩
  · rw [x.joined_col ok _ (Nat.zero_le _),x.start,base]
  · intro i hi
    have le : q+r ≤ i := by simpa [seam,cols,rows] using hi
    rw [joined,if_neg (by omega),Nat.sub_eq_zero_of_le le,ok.base]
  · intro i e he
    by_cases hi : i < q
    · have eq := Option.some.inj (he.symm.trans (earlier r i hi))
      subst e
      rw [x.joined_col ok i hi.le,x.joined_col ok _ hi]
      simpa only [Link,signs _ hi,E.cols _ hi] using x.link i _ (earlier r i hi)
    have lo : i < q+r := by
      simpa [seam,cols,rows] using List.getElem?_eq_some_iff.mp he |>.choose
    let j := r+q-i-1
    have hj : j < r := by unfold j;omega
    have idx : i = r-(j+1)+q := by unfold j;omega
    have le := seam_row q q hj
    rw [← idx] at le
    have eq := Option.some.inj (he.symm.trans le)
    subst e
    rw [show i+1 = r-j+q by omega,idx,x.joined_row _ _ hj,x.joined_row _ _ hj.le]
    refine ⟨ok.steps _ hj,?_⟩
    rw [ok.sizes _ hj,ok.sizes _ hj.le,rowRank]
    simp [hits,pending,remainingColumns]

theorem join_wave (T : Fill h.right) :
    ((x.join E base signs ok).val.imageAt E.total_eq).wave (singleRoot T) =
      (h.chainAmp F r (singleRoot T) : Tableau x.virtualSeries.top → ℂ) := by
  funext U
  change h.chainAmp (fun i => x.joined F (r-i+q)) r _ U = _
  rw [chainAmp,chainAmp,wave_congr h (G := F) (x.joined_row F),x.joined_row _ _ (Nat.zero_le _)]

end Fourier.RectangleSchedule.Geometry.Seam
