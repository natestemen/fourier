import Fourier.StaircaseFourierBundle
import Fourier.StaircaseSweepMobileRegion
import Fourier.StaircaseSweepRate

/-!
# Lifting the two signed regions to a single logical input space

The coherent word is specified separately at each complete file on
the appropriate signed space. Unoccupied files contribute zero. In
particular the local estimate is never multiplied by the number of
irreducible shapes, their dimensions, or the number of sizes.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open Cut.Axes

open CliffordT

variable {m n p b q Q : ℕ} {R : Type} [Fintype R] {s : Orientation}
    {late : Bool} {big : M ≤ b} {A : Address b R q Q} {E : Maps b R s q}

def quota (b : ℕ) := 16*(2*M+1)*b*ranks (b/M)

def ledger (D : Sweep.Layout n b) (late : Bool) :=
  if late then D.back.ledger D.label .vertical else D.front.ledger D.label .horizontal

theorem quota_both (D : Sweep.Layout n b) : Sweep.Mobile.slots D.ledger ≤ quota b := by
  have h : Sweep.Mobile.slots D.ledger = (D.ledger.map Sweep.Meeting.letters).sum +
      (D.ledger.map Sweep.Meeting.cells).sum := by
    unfold Sweep.Mobile.slots
    induction D.ledger with
    | nil => simp
    | cons z zs ih => simp only [List.map_cons,List.sum_cons,ih]; omega
  rw [h]
  have large := Nat.le_mul_of_pos_right (12*(2*M+1)*b) (Nat.succ_pos (b/M).log2)
  unfold quota
  have u := D.letter_bound
  unfold ranks at u ⊢
  linarith only [u,D.cell_bound,large]

theorem quota_le (D : Sweep.Layout n b) (late : Bool) :
    Sweep.Mobile.slots (ledger D late) ≤ quota b := by
  have h := quota_both D
  simp only [Sweep.Layout.ledger,Sweep.Mobile.slots,List.map_append,List.sum_append] at h
  cases late <;> simp only [ledger,Sweep.Mobile.slots,Bool.false_eq_true,if_false,if_true] <;> omega

def single (A : Address b R q Q) (z : Tag b R) (v : State q) : State Q :=
  store A (PiLp.single 2 z v)

theorem collect (A : Address b R q Q) (x : Bundle b R q) :
    store A x = ∑ z, single A z (x.ofLp z) := by
  unfold single
  rw [← map_sum]
  congr 1
  ext z i
  simp [WithLp.ofLp_sum]

theorem single_zero (A : Address b R q Q) (z : Tag b R) : single A z 0 = 0 := by
  have h : (PiLp.single 2 z 0 : Bundle b R q) = 0 := by
    ext j
    simp [PiLp.single_apply]
  rw [single,h,map_zero]

def slots (m : ℕ) := (m+1)^4

def Pointwise (E : Maps b R s q) (big : M ≤ b) (late : Bool) (m p : ℕ)
    (z : Tag b R) (h : Sweep.Complete z.2.2) (U : Circuit q) : Prop :=
  ∀ v, Sweep.WordSigned (layoutAt big z h).label (direction late) v →
    dist (eval U ((E z).placed (positionAt late false z).reach v))
      ((E z).placed (positionAt late true z).reach v) ≤
      (Sweep.Mobile.slots (ledger (layoutAt big z h) late) : ℝ) *
        tol (localBits m p (slots m)) * Sweep.amplitudeNorm v

structure Region (A : Address b R q Q) (E : Maps b R s q) (big : M ≤ b)
    (late : Bool) (m p : ℕ) where
  word : Circuit Q
  blocks : Tag b R → Circuit q
  local_ok : ∀ z h, Pointwise E big late m p z h (blocks z)
  run : ∀ z (h : Sweep.Complete z.2.2) v,
    Sweep.WordSigned (layoutAt big z h).label (direction late) v →
    let x := (E z).placed (positionAt late false z).reach v
    eval word (single A z x) = single A z (eval (blocks z) x)

namespace Region
variable (U : Region A E big late m p)

theorem apply (x : Source b R) :
    eval U.word (view A E late false x) =
      store A (applyAt U.blocks (bundle E late false x)) := by
  change eval U.word (store A (bundle E late false x)) = _
  rw [collect,collect,map_sum]
  refine Finset.sum_congr rfl fun z _ => ?_
  change eval U.word (single A z (field E late false x z)) =
    single A z (eval (U.blocks z) (field E late false x z))
  by_cases h : Sweep.Complete z.2.2
  · exact U.run z h _ (active big late x z h)
  rw [absent _ _ _ _ _ h]
  simp [single_zero]

def loss (b m p : ℕ) := (quota b : ℝ) * tol (localBits m p (slots m))

theorem close (x : Source b R) :
    dist (eval U.word (view A E late false x)) (view A E late true x) ≤ loss b m p * ‖x‖ := by
  rw [U.apply]
  change dist _ (store A (bundle E late true x)) ≤ _
  rw [(store A).isometry.dist_eq,← (bundle E late false).norm_map x]
  refine applyAt_close (mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)) _ ?_
  intro z
  change dist (eval _ (field E late false x z)) (field E late true x z) ≤
    _ * ‖field E late false x z‖
  by_cases h : Sweep.Complete z.2.2
  · refine (U.local_ok z h _ (active big late x z h)).trans ?_
    rw [field,placed_norm]
    apply mul_le_mul_of_nonneg_right _ (Real.sqrt_nonneg _)
    exact mul_le_mul_of_nonneg_right (Nat.cast_le.mpr (quota_le _ _)) (tol_nonneg _)
  rw [absent _ _ _ _ _ h,absent late true E x z h]
  simp

end Region
end Fourier.Staircase.Transform
