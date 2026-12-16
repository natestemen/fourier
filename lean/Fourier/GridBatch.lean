import Fourier.GridFourier

/-!
# The actual grouped program on coherent sizes

The size and the reference jointly index arbitrary amplitudes.
One public schedule is used in every summand. The zero statement
includes the complete saved record, not only its shape component.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Young Contents Contents.Reading.Bank Layout Strip

variable {n b : ℕ} {R : Type} [Fintype R] (sch : Schedule b) (small : n ≤ b)
    (s : Orientation)

def atSize (d : Fin (n+1)) : d.val ≤ b := (Nat.le_of_lt_succ d.isLt).trans small

def retained (x : EuclideanSpace ℂ (Input n R)) (d : Fin (n+1)) (r : R)
    (m : Record d.val b) (l : Label d.val) :=
  runBank sch (atSize small d) (groupedGrid sch d.val s) (fun g => x (⟨d,g⟩,r)) m (lastLabel s l)

theorem retained_eq (x : EuclideanSpace ℂ (Input n R)) (d : Fin (n+1)) (r : R)
    (m : Record d.val b) (l : Label d.val) :
    retained sch small s x d r m l =
      if m = blank _ then unitary (canonical n) x (⟨d,l⟩,r) else 0 :=
  grouped_fourier sch (atSize small d) s _ m l

def batchedGrid (x : EuclideanSpace ℂ (Input n R)) : EuclideanSpace ℂ (Output n R) :=
  WithLp.toLp 2 fun a => retained sch small s x a.1.1 a.2 (blank _) a.1.2

theorem batchedGrid_eq (x : EuclideanSpace ℂ (Input n R)) :
    batchedGrid sch small s x = unitary (canonical n) x := by
  ext ⟨⟨d,l⟩,r⟩
  exact (retained_eq sch small s x d r (blank _) l).trans (if_pos rfl)

theorem batchedGrid_inverse (y : EuclideanSpace ℂ (Output n R)) :
    batchedGrid sch small s ((unitary (canonical n)).symm y) = y := by
  rw [batchedGrid_eq, LinearIsometryEquiv.apply_symm_apply]

theorem batchedGrid_basis (a : Input n R) :
    batchedGrid sch small s (EuclideanSpace.basisFun (Input n R) ℂ a) =
    Young.column (canonical n) a := by
  rw [batchedGrid_eq,unitary_basis]

end Fourier.RectangleSchedule.UnitGrid.Chunks
