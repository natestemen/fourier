import Fourier.OpenEncoder
import Fourier.SliceDelta

/-!
# The initial open coefficient on a single endpoint pair

The old row chain is read directly from the left tableau coordinate.
The remaining endpoint may be nonempty. Its coefficient is a vector on
deletion masks, not in general a basis mask.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.EndSpace
open Young Contents Young.SignedInduction DiagramWindow Edge

variable {g : Geometry} {r q : ℕ} (s : g.Opposite r q)
  (T : Fill g.right) (U : Fill g.left) (x : g.OpenInput r q)

theorem entry_seam (p : g.Pending q 0) (l : Label (g.rank 0)) :
    entry s ((T,U),x) (p,l) =
      openSeamState s (singleRoot T) (singleRoot U) (Nat.zero_le q) (g.firstSeam r q x) p l := by
  simp only [entry,boundaryInput,openStart,openEncoded,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul,renameSpace_apply,Pi.single_apply,Prod.mk.injEq]
  rw [Fintype.sum_eq_single (T,U),Fintype.sum_eq_single (g.firstSeam r q x)]
  · simp
  · intro y hy
    simp [Equiv.symm_apply_eq,hy]
  · intro a ha
    simp [ha]


/-- The old row profile and the future meet at the actual valley. -/
def inputRows (x : g.OpenInput r q) (i : ℕ) := x.shape (r-i)

def delayed (p : g.Pending q 0) :=
  openFuture s (singleRoot T) (Nat.zero_le q) (g.firstSeam r q x) p

theorem entry_factor (p : g.Pending q 0) (P Q : Fill g.left) :
    entry s ((T,U),x) (p,⟨_,P,Q⟩) =
      (g.rowWave (inputRows x) r P * origin (delayed s T x p) P (x.shape r).card) *
        (if Q = U then 1 else 0) := by
  rw [entry_seam,openSeamState,rootedSeam,rooted]
  have e : (g.firstSeam r q x).shape = x.shape := transport_shapes _ _ _
  rw [e,colWave,rowWave,x.start,if_pos rfl,one_mul]
  have he : origin (singleRoot U) Q g.left.card = if Q = U then 1 else 0 := by
    rw [origin_eq _ _ le_rfl,take_full,singleRoot_eq]
  dsimp only [Nat.add_zero,Nat.sub_zero]
  exact congrArg (_ * ·) he

theorem entry_off (p : g.Pending q 0) (l : Label (g.rank 0))
    (off : l.1.val ≠ g.left) : entry s ((T,U),x) (p,l) = 0 := by
  rw [entry_seam,openSeamState,rootedSeam,rooted,colWave,rowWave,Cut.start,if_neg off,
    zero_mul,mul_zero]


end Fourier.RectangleSchedule.Geometry.EndSpace
