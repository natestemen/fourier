import Fourier.CutBinary
import Fourier.GridHilbert

/-!
# Fixed-width encoding of the current matching and path

All sizes, saved labels and points in the schedule use the same
slot count. A smaller branch writes zeros past its last slot.
-/

noncomputable section
open scoped Classical symmDiff
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Position
open Strip Binary CliffordT Finset
variable {n d : ℕ} {s : Orientation} (P : Position d) (x : LabelsAt s P)

def matching (i : Fin d) := pairSlot (P.partners x i.val)
def changes (i : Fin P.path.length) := pairSlot (P.delta x i.val)

theorem match_fit (small : d ≤ n) (i : Fin d) : Fits n (P.matching x i) := by
  apply pairSlot_range (P.one_partner x i.isLt)
  intro p hp
  have e := P.pending_bound (List.mem_toFinset.mp (mem_filter.mp hp).1)
  exact ⟨e.1.trans_le small,e.2.trans_le small⟩

theorem change_fit (small : d ≤ n) (i : Fin P.path.length) : Fits n (P.changes x i) := by
  apply pairSlot_range (P.one_delta x _ i.isLt)
  intro p hp
  have fit : p.1 < d ∧ p.2 < d := by
    rcases mem_union.mp (symmDiff_subset_union hp) with h|h
    · exact P.inside x i.val h
    · exact P.inside x (i.val+1) h
  exact ⟨fit.1.trans_le small,fit.2.trans_le small⟩

def cutBits (n : ℕ) := width n n + width n (2*n)

def encode (n : ℕ) : Bits (cutBits n) :=
  Fin.append (array n n (P.matching x)) (array n (2*n) (P.changes x))

theorem encode_inj (small : d ≤ n) : Function.Injective (fun x : LabelsAt s P => P.encode x n) := by
  intro x y e
  obtain ⟨a,b⟩ := pieces e
  have eq1 := array_inj small (P.match_fit x small) (P.match_fit y small) a
  have eq2 := array_inj (P.length.trans_le (Nat.mul_le_mul_left 2 small))
    (P.change_fit x small) (P.change_fit y small) b
  exact P.recover x
    (fun i hi => pairSlot_inj (P.one_partner x hi) (P.one_partner y hi) (congrFun eq1 ⟨i,hi⟩))
    (fun j hj => pairSlot_inj (P.one_delta x j hj) (P.one_delta y j hj) (congrFun eq2 ⟨j,hj⟩))

end Fourier.RectangleSchedule.UnitGrid.Chunks.Position
