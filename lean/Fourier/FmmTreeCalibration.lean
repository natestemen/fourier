import Fourier.FmmTreeControls

/-!
# One compiled sparse tree on a coherent bank of changing geometries

Validity on initialized inputs is sufficient. The ideal extension uses
the actual integer angle on other basis words. One fixed Clifford+T
circuit and one global operator estimate cover the entire superposition.
A geometry may have a different finite label type for each classical
data register, including a different number of occupied slots.
-/

noncomputable section
namespace Fourier.Fmm.Tree.Lookup
open FiniteExterior Real CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic CliffordT.Rotation CliffordT.Synthesis CliffordT.Digit
variable {a : Plan} {n m k : ℕ} {Z : Type*} [Fintype Z] (q : Lookup a n m k)

structure Calibration where
  angle : Fin m → Bits n → ℝ
  close : ∀ i x, Fmm.Gate.Close a
    (physical (q.table i) (q.enable i) (q.left i) (q.parent i) x) (angle i x)

namespace Calibration
variable {q} (C : q.Calibration) (wire : Fin m ↪ Fin n)

def level (i : Fin m) : Unitary (n+work a k+1) :=
  exchanged (work a k) (wire i)
    (Fmm.Gate.reference a (q.table i) (q.enable i) (q.left i) (q.parent i) (C.angle i))

def reference := product (C.level wire) (List.finRange m)

theorem compiled (K : Routine) :
    Block n (work a k) (q.circuit K wire) (C.reference wire)
      ((m:ℝ)*Fmm.Gate.allowance a) (m*levelPrice a K k) := by
  have e (i : Fin m) : Block n (work a k) (q.level K wire i)
      (C.level wire i) (Fmm.Gate.allowance a) (levelPrice a K k) :=
    Block.placeAt (Fmm.Gate.compiled a K _ _ _ _ _ (C.close i)) (wire i)
  simpa only [List.length_finRange] using collect e (List.finRange m)

theorem recurrence (i : Fin m) (ψ : State (n+work a k+1)) (x : Bits n) (z : Bool) :
    sample (work a k) (C.level wire i ψ) x z =
      (cos (C.angle i (Function.update x (wire i) z)):ℂ)*sample (work a k) ψ x z +
      (sin (C.angle i (Function.update x (wire i) z)):ℂ) *
        (if x (wire i) then sample (work a k) ψ (flip (wire i) x) z
          else -sample (work a k) ψ (flip (wire i) x) z) :=
  exchange_row _ _ _ _ (Fmm.Gate.reference_pair a _ _ _ _ _) ψ x z

def tailFrom (r : ℕ) := product (C.level wire) ((List.finRange m).drop r)

theorem next (i : Fin m) :
    C.tailFrom wire i.val = (C.tailFrom wire (i.val+1)).trans (C.level wire i) := by
  have h : i.val < (List.finRange m).length := by simp
  have e : (List.finRange m)[i.val] = i := by rw [List.getElem_finRange]; rfl
  rw [tailFrom,tailFrom,List.drop_eq_getElem_cons h,e,product]

variable (T : Tree n m Z) (ψ : State (n+work a k+1)) (z : Bool) (F : Bits n → ℂ)
  (independent : ∀ x i v, F (Function.update x (T.wire i) v) = F x)
  (exactAt : ∀ x, F x ≠ 0 → ∀ i, C.angle i x = T.theta i x)
  (start : ∀ x, sample (work a k) ψ x z = (T.initial x:ℂ)*F x)

include independent exactAt start in
theorem stage (r : ℕ) (hr : r ≤ m) (x : Bits n) :
    sample (work a k) (C.tailFrom T.wire r ψ) x z = (T.amplitude r x:ℂ)*F x := by
  induction hr using Nat.decreasingInduction generalizing x with
  | self =>
    rw [tailFrom,List.drop_eq_nil_of_le (by simp),product,T.start]
    exact start x
  | of_succ r hr ih =>
    let i : Fin m := ⟨r,hr⟩
    have e : F (flip (T.wire i) x) = F x := by rw [T.flip_as_update,independent]
    change sample _ (C.tailFrom T.wire i.val ψ) x z = _
    rw [next,LinearIsometryEquiv.trans_apply,recurrence,ih,ih,e]
    by_cases h : F x = 0
    · simp [h]
    rw [exactAt _ (by rw [independent]; exact h),T.theta_update]
    exact T.telescope i x (F x)

include independent exactAt start in
theorem prepared (x : Bits n) :
    sample (work a k) (C.reference T.wire ψ) x z = (T.amplitude 0 x:ℂ)*F x := by
  exact C.stage T ψ z F independent exactAt start 0 (Nat.zero_le _) x

end Calibration

variable {I : Type*} {Y : I → Type*} [∀ i, Fintype (Y i)]
  {T : (i : I) → Tree n m (Y i)} (b : (i : I) → Table a (T i))
  (site : Bits n → Option I)

open Classical in
def chart : q.Calibration where
  angle j x := match site x with
    | none => physical (q.table j) (q.enable j) (q.left j) (q.parent j) x
    | some i => if q.ValidAt (b i) x then (T i).theta j x
      else physical (q.table j) (q.enable j) (q.left j) (q.parent j) x
  close j x := by
    cases site x with
    | none => simp [Fmm.Gate.Close,sq_nonneg]
    | some i =>
      dsimp only
      split
      · next h =>
        rw [physical,h.active,h.first,h.total]
        exact (b i).close j x
      · simp [Fmm.Gate.Close,sq_nonneg]

theorem chart_prepared (i : I) (ψ : State (n+work a k+1)) (z : Bool) (F : Bits n → ℂ)
    (independent : ∀ x j v, F (Function.update x ((T i).wire j) v) = F x)
    (valid : ∀ x, F x ≠ 0 → site x = some i ∧ q.ValidAt (b i) x)
    (start : ∀ x, sample (work a k) ψ x z = ((T i).initial x:ℂ)*F x)
    (x : Bits n) :
    sample (work a k) ((q.chart b site).reference (T i).wire ψ) x z =
      ((T i).amplitude 0 x:ℂ)*F x := by
  apply Calibration.prepared _ _ _ _ _ independent _ start
  intro y hy j
  obtain ⟨e,h⟩ := valid y hy
  simp [chart,e,h]

end Fourier.Fmm.Tree.Lookup
