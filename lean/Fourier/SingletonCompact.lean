import Fourier.SingletonRetained

/-!
# The exact skew matrix after erasing flat positions

The public permutation can exchange any two surviving names, even
when arbitrarily many flat positions intervene. The physical kernel
then uses exactly the corresponding permutation on the compacted
Young diagram path, with the original content and sign convention.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Retained
open Geometry Young Strip Contents Young.StripSeed Equiv

variable {n k m j : ℕ} {s : Orientation} {μ : Shape m}
    (P : Retained k m) (U : Slots n k) (hj : j ≤ n) (g : GroupN k)
    {T S : Tableau μ} {F G : ℕ → YoungDiagram}

theorem read_box (h : P.Reads U j F T) (i : Fin P.count) :
    difference (F (n-(U.offset+(P.select i).val)+j))
      (F (n-(U.offset+((P.select i).val+1))+j)) = T.box (P.interval.slot i) := by
  have hi := (P.select i).isLt
  rw [h _ hi.le,h _ hi,(P.at_select i).1,(P.at_select i).2]
  exact difference_eq (path_adds T (P.interval.slot i).isLt)

theorem read_inj (h : P.Reads U j F T) (h' : P.Reads U j F S)
    (ext : Skew.Exterior P.interval T S) : T = S := by
  apply Tableau.ext
  intro i
  by_cases hi : i ∈ Set.range P.interval.slot
  · obtain ⟨i,rfl⟩ := hi
    exact (P.read_box U h i).symm.trans (P.read_box U h' i)
  · exact ext i hi

theorem ranks (h : P.Reads U j F T) (h' : P.Reads U j G S)
    {u : GroupN P.count} (lift : ∀ i, g (P.select i) = P.select (u i))
    (v : GroupN P.count) :
    (U.rowBand s hj g).Ranks ((U.rowBand s hj g).kernel.view G)
      ((U.rowBand s hj g).kernel.view F) (P.p 0) v ↔ v = u := by
  have eq (i : Fin P.count) :
      (U.rowBand s hj g).locate ((U.rowBand s hj g).kernel.view G) (P.p 0+(v i).val) =
        image (U.rowBand s hj g).p
          ((U.rowBand s hj g).locate ((U.rowBand s hj g).kernel.view F) (P.p 0+i.val)) ↔
      v i = u i := by
    rw [P.locate U hj g h',P.locate U hj g h,U.local_name,lift,
      Nat.add_right_inj,Fin.val_inj,P.injective.eq_iff]
  constructor
  · intro hh;exact Equiv.ext fun i => (eq i).mp (hh i)
  · rintro rfl i;exact (eq i).mpr rfl

theorem weight (h : P.Reads U j F T) (h' : P.Reads U j G S)
    {u : GroupN P.count} (lift : ∀ i, g (P.select i) = P.select (u i)) :
    let D := (U.rowBand s hj g).kernel
    D.weight (D.view G) (D.view F) =
      (Skew.entry u (eigen μ S ∘ P.interval.slot) (eigen μ T ∘ P.interval.slot) : ℂ) := by
  let B := U.rowBand s hj g
  have left := P.read_card (s := s) U hj g h 0 (Nat.zero_le _)
  have right := P.read_card (s := s) U hj g h k le_rfl
  change B.evaluate (B.kernel.view G) (B.kernel.view F)
    ((B.kernel.view F) (n-(U.offset+0)+j)).card
    (((B.kernel.view F) (n-(U.offset+k)+j)).card - ((B.kernel.view F) (n-(U.offset+0)+j)).card)
    = _
  rw [left,right]
  change B.evaluate (B.kernel.view G) (B.kernel.view F) (P.p 0) P.count = _
  have sel : ∃ v : GroupN P.count, B.Ranks (B.kernel.view G) (B.kernel.view F) (P.p 0) v :=
    ⟨u,(P.ranks U hj g h h' lift u).mpr rfl⟩
  rw [RowBand.evaluate,dif_pos sel,(P.ranks U hj g h h' lift _).mp sel.choose_spec]
  have hf : (fun i : Fin P.count => B.letter (B.kernel.view F) (P.p 0+i.val)) =
      eigen μ T ∘ P.interval.slot := funext (P.letter U hj g h)
  have hg : (fun i : Fin P.count => B.letter (B.kernel.view G) (P.p 0+i.val)) =
      eigen μ S ∘ P.interval.slot := funext (P.letter U hj g h')
  rw [hf,hg]

def transpose (i l : Fin P.count) : GroupN k := swap (P.select i) (P.select l)

theorem transpose_at (i l t : Fin P.count) :
    P.transpose i l (P.select t) = P.select (swap i l t) := by
  simp only [transpose,swap_apply_def,P.injective.eq_iff]
  split_ifs <;> rfl

theorem transpose_phase (d : Orientation) {i l : Fin P.count} (ne : i ≠ l) :
    d.character (P.transpose i l) = d.phase := by
  cases d
  · simp [Orientation.character,Orientation.phase,transpose,
      Perm.sign_swap (P.injective.ne ne)]
  · rfl

theorem transpose_weight (h : P.Reads U j F T) (h' : P.Reads U j G S) (i l : Fin P.count)
    (nz : (representation m).rep μ (swap (P.interval.slot i) (P.interval.slot l)) S T ≠ 0) :
    let D := (U.rowBand s hj (P.transpose i l)).kernel
    D.weight (D.view G) (D.view F) =
      ((representation m).rep μ (swap (P.interval.slot i) (P.interval.slot l)) S T : ℂ) := by
  rw [← Interval.embed_swap] at nz ⊢
  rw [Skew.matrix_entry,if_pos (Skew.outside P.interval (swap i l) S T nz)]
  exact P.weight U hj _ h h' (P.transpose_at i l)

end Fourier.RectangleSchedule.UnitGrid.Retained
