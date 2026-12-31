import Fourier.StaircaseSweepAddress
import Fourier.StaircaseSweepExecute

/-!
# The two plans of the staircase Fourier transform

The diagrams and their stable permutations determine both partitions.
The common frontier is identical even though the partitions are not.
Each plan realizes the corresponding signed subspace map on arbitrary
inputs, not only the vectors prepared by the bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Layout
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.UnitGrid.Arbitrary
open RectangleSchedule.Geometry Contents Contents.Reading Young Strip Cut.Axes

variable {n b : ℕ} (D : Layout n b) (d s : Orientation)

theorem strict : (D.partition d).Whole D.branch.keys.before := by
  rintro _ _ ⟨X,rfl⟩ ⟨Y,rfl⟩ i j l k xi yj xl yk
  have a : D.branch.keys.row i = D.branch.keys.row l :=
    (X.key i xi).trans (X.key l xl).symm
  have b : D.branch.keys.col j = D.branch.keys.col k :=
    (Y.key j yj).trans (Y.key k yk).symm
  have hi := xi.2.trans_le X.run.bound
  have hj := yj.2.trans_le Y.run.bound
  have hl := xl.2.trans_le X.run.bound
  have hk := yk.2.trans_le Y.run.bound
  simp only [Cut.Keys.before,List.mem_filter,mem_cells,hi,hj,hl,hk,Cut.Keys.first,a,b]

theorem weak : (D.partition d).Whole D.branch.keys.after := by
  rintro _ _ ⟨X,rfl⟩ ⟨Y,rfl⟩ i j l k xi yj xl yk
  have a : D.branch.keys.row i = D.branch.keys.row l :=
    (X.key i xi).trans (X.key l xl).symm
  have b : D.branch.keys.col j = D.branch.keys.col k :=
    (Y.key j yj).trans (Y.key k yk).symm
  have hi := xi.2.trans_le X.run.bound
  have hj := yj.2.trans_le Y.run.bound
  have hl := xl.2.trans_le X.run.bound
  have hk := yk.2.trans_le Y.run.bound
  simp only [Cut.Keys.after,List.mem_filter,mem_cells,hi,hj,hl,hk,Cut.Keys.first,a,b]

theorem first_exists :
    Nonempty (Plan (D.partition .horizontal) D.branch.seam D.branch.keys.after
      (initial n n) (cells n n)) := by
  obtain ⟨cs,e,p⟩ := D.branch.reached
  have eq := (List.perm_append_right_iff _).mp (D.branch.keys.all.symm.trans e)
  exact Partition.tile (.start n) p e ((D.strict _).perm eq) (D.weak _)

def first := D.first_exists.some

def last : Plan (D.partition .vertical) (finalPath n n) [] D.branch.seam D.branch.keys.after :=
  (Partition.tile D.branch.reached D.branch.tail (by rw [List.append_nil]) (D.weak _)
    (Partition.empty _)).some

theorem first_cells : (D.first.frames.flatMap Frame.cells).Perm D.branch.keys.before :=
  D.first.exact_cells D.branch.keys.all

theorem last_cells : (D.last.frames.flatMap Frame.cells).Perm D.branch.keys.after :=
  D.last.exact_cells (by rw [List.append_nil])

theorem signed_runs {z : D.branch.State s → ℂ}
    (ok : Signed D.file (directions d) (atFile s D.file) z) :
    ∀ c X, (D.partition d).has c X → Character s d c X D.branch.reached z := by
  rintro c _ ⟨A,rfl⟩ g
  have h := ok.2 (c,A.block) _ (D.selected _) A.band A.bounded A.lineNo g
  rw [Cut.Axes.carrier s D.file _ _ (D.selected _) A.band] at h
  change A.interval.anyCarrier (axis c) s D.branch.reached g z = _
  simp only [Address.interval,Cut.Axes.line,Slots.anyCarrier,Slots.sub_perm]
  exact h

theorem sorted_signed {v : GroupN n → ℂ}
    (ok : Signed D.file (directions d) (orig n b) v) :
    (D.partition d).Signed d (Cut.input D.branch.image D.branch.domain v) := by
  apply (signed_iff _ .horizontal _ D.branch.reached _).mp
  apply D.signed_runs
  constructor
  · intro p ha
    obtain ⟨a,h⟩ := D.full p
    simp [ha] at h
  intro p a ha j hj i g
  apply (D.branch.atBand_across .horizontal (embed n false p) (embed n true p) (b/M) a.1 j hj
    ((Reading.run (directions d p j) (diagram a.1 j) i).embed g) v).trans
  exact (congrArg (D.branch.left .horizontal) (ok.2 p a ha j hj i g)).trans (map_smul _ _ _)

/-- Only the initial relabeling, the entry permutation code and the
contracted first region appear in the implementation. -/
def left : (GroupN n → ℂ) →ₗ[ℂ] (D.branch.State s → ℂ) :=
  (D.first.execute s .horizontal).comp
    ((Cut.input D.branch.image D.branch.domain).trans (renameSpace (native s n).symm)).toLinearMap

def right : (D.branch.State s → ℂ) →ₗ[ℂ] (Label n → ℂ) :=
  (Cut.output D.branch.image⁻¹ D.branch.domain⁻¹).toLinearMap.comp
    ((Cut.Branch.read s).comp (D.last.execute s .vertical))

theorem left_eq (z : GroupN n → ℂ) (ok : Signed D.file Cut.Axes.before (orig n b) z) :
    D.left s z = D.branch.left s z := by
  have h := D.sorted_signed .horizontal (v := z) (by rwa [horizontal_first])
  have init (v : GroupN n → ℂ) : anyCut s (.start n) v = v ∘ native s n := by
    change anyCut s (.of_ready (ready_initial n n)) v = _
    rw [anyCut_public s (ready_initial n n),cutMap_initial]
  have eq := D.first.correct (s := s) (.start n) D.branch.reached h
  rw [init] at eq
  exact eq

theorem right_eq (z : D.branch.State s → ℂ)
    (ok : Signed D.file Cut.Axes.after (atFile s D.file) z) :
    D.right s z = D.branch.right s z := by
  have h := D.signed_runs .vertical s (z := z) (by rwa [vertical_last])
  have eq := D.last.on_input D.branch.reached
    (D.branch.reached.after D.branch.tail (es := []) (by rw [List.append_nil])) h
  simp only [right,Cut.Branch.right,LinearMap.comp_apply,eq,LinearEquiv.coe_coe]
  rw [Cut.Branch.rest,transfer_eq]
  rfl

end Fourier.Staircase.Sweep.Layout
