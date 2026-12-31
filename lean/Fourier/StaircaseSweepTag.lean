import Fourier.StaircaseSweepStore
import Fourier.StaircaseSweepJoint

/-!
# Binary spectator labels for the controlled mixed operation

The live middle vertex is omitted from both incident edges. Every
other edge retains its original address. Read the suffix backwards
from the fixed end of the path. This avoids copying a full partition
into the tag when moving to the next crossing.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.Staircase.Sweep.Site
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks
open RectangleSchedule.UnitGrid.Chunks.Binary CliffordT YoungDiagram Finset

variable {b : ℕ} (S : Site b)

def middle := vertex S.rows S.cell - 1

def changes (z : S.Live) (i : ℕ) :=
  if i = S.middle ∨ i = S.middle+1 then ∅
  else (z.val.val.shape i).cells ∆ (z.val.val.shape (i+1)).cells

private def sample (z : S.Live) : S.Input := S.crossing.incoming ⟨z.val,z.property.some⟩

private theorem visible (z : S.Live) (j : ℕ) (h : j ≠ S.middle+1) :
    (S.sample z).shape j = z.val.val.shape j := Function.update_of_ne h _ _

theorem width (z : S.Live) (i : Fin S.src.length) :
    (S.changes z i.val).card ≤ S.geom.capacity (S.src.get i) := by
  rw [changes]
  split
  · simp
  · next h =>
    rw [← S.visible z _ (by omega),← S.visible z _ (by omega)]
    exact Store.change_cap (S.sample z) i

def updates (z : S.Live) : Fin (Store.count S.geom S.src) → Cell :=
  (fun j : Store.Address S.geom S.src =>
    Store.position (S.changes z j.1.val) j.2.val) ∘ finSigmaFinEquiv.symm

theorem updates_fit (z : S.Live) (j : Fin (Store.count S.geom S.src)) :
    Fits b (S.updates z j) := by
  obtain ⟨⟨i,k⟩,rfl⟩ :=
    (finSigmaFinEquiv (n := fun i => S.geom.capacity (S.src.get i))).surjective j
  simp only [updates,Function.comp_apply,Equiv.symm_apply_apply,changes]
  split
  · simp [Store.position,Fits]
  · next h =>
    rw [← S.visible z _ (by omega),← S.visible z _ (by omega)]
    exact Store.change_fit S.ready S.cap (S.sample z) _ _

theorem updates_eq {z u : S.Live} (e : S.updates z = S.updates u) (i : Fin S.src.length) :
    S.changes z i.val = S.changes u i.val := by
  ext c
  rw [Store.listed _ (S.width z i),Store.listed _ (S.width u i)]
  have h (j : Fin (S.geom.capacity (S.src.get i))) :
      Store.position (S.changes z i.val) j.val = Store.position (S.changes u i.val) j.val := by
    let f : Store.Address S.geom S.src ≃ Fin (Store.count S.geom S.src) := finSigmaFinEquiv
    have P := congrFun e (f ⟨i,j⟩)
    unfold updates at P
    simp only [Function.comp_apply] at P
    have v : finSigmaFinEquiv.symm (f ⟨i,j⟩) = (⟨i,j⟩ : Store.Address S.geom S.src) := f.symm_apply_apply _
    rw [v] at P
    exact P
  simp_rw [h]

/-- Recover the right endpoint of the active pair using only the
unchanged suffix and the fixed right boundary. -/
theorem suffix_eq {z u : S.Live} (e : S.updates z = S.updates u) (j : ℕ)
    (hj : S.middle + 2 ≤ j) : z.val.val.shape j = u.val.val.shape j := by
  suffices h : ∀ n i, S.src.length ≤ i+n → S.middle+2 ≤ i →
      z.val.val.shape i = u.val.val.shape i from
    h S.src.length j (by omega) hj
  intro n
  induction n with
  | zero =>
    intro i hi _
    rw [z.val.val.outside.finish i hi,u.val.val.outside.finish i hi]
  | succ n ih =>
    intro i hi lo
    by_cases h : i < S.src.length
    · have v := S.updates_eq e ⟨i,h⟩
      have ne : ¬(i = S.middle ∨ i = S.middle + 1) := by omega
      have next := ih (i+1) (by omega) (by omega)
      simp only [changes,if_neg ne,next,symmDiff_left_inj] at v
      exact YoungDiagram.ext v
    · rw [z.val.val.outside.finish _ (by omega),u.val.val.outside.finish _ (by omega)]

def tagBits (b : ℕ) := storeSize b + Binary.width b b

def tag (z : S.Live) : Bits (tagBits b) :=
  Fin.append (Fin.append (Store.pending (bitReserve b) z.val.val.bits)
    (array b (2*b) (S.updates z))) (fun _ => false)

theorem tag_injective (bal : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows)
    (small : S.todo.length ≤ bitReserve b) : Function.Injective S.tag := by
  intro z u e
  obtain ⟨x,_⟩ := pieces e
  obtain ⟨a,c⟩ := pieces x
  have eq := array_inj (Store.count_bound S.ready S.cap bal)
    (S.updates_fit z) (S.updates_fit u) c
  refine Subtype.ext (Subtype.ext (Spectator.ext (Store.pending_inj small a) ?_))
  funext i
  induction i with
  | zero => rw [z.val.val.outside.start,u.val.val.outside.start]
  | succ i ih =>
    by_cases h : i < S.src.length
    · by_cases middle : i = S.middle
      · rw [middle]
        exact z.val.val.blank.trans u.val.val.blank.symm
      by_cases right : i = S.middle + 1
      · rw [right]
        exact S.suffix_eq eq _ le_rfl
      have v := S.updates_eq eq ⟨i,h⟩
      have ne : ¬(i = S.middle ∨ i = S.middle + 1) := by omega
      simp only [changes,if_neg ne,ih,symmDiff_right_inj] at v
      exact YoungDiagram.ext v
    · rw [z.val.val.outside.finish _ (by omega),u.val.val.outside.finish _ (by omega)]

end Fourier.Staircase.Sweep.Site
