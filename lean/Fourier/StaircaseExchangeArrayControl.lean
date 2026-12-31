import Fourier.StaircaseExchangeArray

/-!
# One array program for all control sectors

Inside a sector a cell can have a different address or be inactive.
The gate word at the public slot is common. If that word preserves
the immutable controls, the operator-norm estimates for different
sectors combine with the maximum error. The final bound is linear
in the public array length and independent of the number of sectors.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Array
open RectangleSchedule CliffordT

variable {ι : Type} [Fintype ι] {E : ι → Type} [∀ i, NormedAddCommGroup (E i)]
    [∀ i, NormedSpace ℂ (E i)] {n : ℕ}

abbrev Space (E : ι → Type) := ∀ i, E i

structure Control (E : ι → Type) [∀ i, NormedAddCommGroup (E i)]
    [∀ i, NormedSpace ℂ (E i)] (n : ℕ) where
  pack : Space E →ₗ[ℂ] State n
  sectors : ∀ v, ‖pack v‖^2 = ∑ i, ‖v i‖^2
  left : ι → ℕ
  right : ι → ℕ
  ideal : ∀ i, Cell → E i →ₗ[ℂ] E i

namespace Control
variable (R : Control E n)

def target (s : Slot) (i : ι) : E i →ₗ[ℂ] E i :=
  match active (R.left i) (R.right i) s with
  | none => LinearMap.id
  | some a => R.ideal i a

def logical (xs : List Slot) (v : Space E) : Space E :=
  fun i => run (R.ideal i) (xs.filterMap (active (R.left i) (R.right i))) (v i)

theorem logical_nil (v : Space E) : R.logical [] v = v := rfl

theorem logical_cons (s : Slot) (xs : List Slot) (v : Space E) :
    R.logical (s::xs) v = R.logical xs (fun i => R.target s i (v i)) := by
  funext i
  rw [logical,logical,List.filterMap_cons,target]
  cases active (R.left i) (R.right i) s <;> rfl

/-- Each actual cell word has the same controls before and after.
Its action *within* each sector need only approximate that cell.
Scratch qubits can be part of the sector. -/
structure AtSlot (s : Slot) (w : Circuit n) (δ : ℝ) where
  op : ∀ i, E i → E i
  preserved : ∀ v, eval w (R.pack v) = R.pack (fun i => op i (v i))
  unit : ∀ i u, ‖R.target s i u‖ = ‖u‖
  error : ∀ i u, ‖op i u - R.target s i u‖ ≤ δ*‖u‖

variable {R} {s : Slot} {w : Circuit n} {δ : ℝ}

theorem AtSlot.norm (a : R.AtSlot s w δ) (v : Space E) :
    ‖R.pack (fun i => R.target s i (v i))‖ = ‖R.pack v‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
  rw [R.sectors,R.sectors]
  simp only [a.unit]

theorem AtSlot.joint (a : R.AtSlot s w δ) (pos : 0 ≤ δ) (v : Space E) :
    ‖eval w (R.pack v) - R.pack (fun i => R.target s i (v i))‖ ≤ δ*‖R.pack v‖ := by
  apply (sq_le_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [a.preserved,← map_sub,R.sectors,mul_pow,R.sectors,Finset.mul_sum]
  refine Finset.sum_le_sum fun i _ => ?_
  rw [← mul_pow]
  exact pow_le_pow_left₀ (norm_nonneg _) (a.error i (v i)) 2

variable {gates : Slot → Circuit n} {xs : List Slot}

def Checks (R : Control E n) (gates : Slot → Circuit n) (xs : List Slot) (δ : ℝ) :=
  ∀ s ∈ xs, Nonempty (R.AtSlot s (gates s) δ)

theorem Checks.unit (ok : R.Checks gates xs δ) (v : Space E) :
    ‖R.pack (R.logical xs v)‖ = ‖R.pack v‖ := by
  induction xs generalizing v with
  | nil => rfl
  | cons s xs ih =>
    obtain ⟨a⟩ := ok s List.mem_cons_self
    rw [logical_cons,ih (fun i hi => ok i (List.mem_cons_of_mem _ hi)),a.norm]

theorem Checks.error (ok : R.Checks gates xs δ) (pos : 0 ≤ δ) (v : Space E) :
    ‖eval (emit gates xs) (R.pack v) - R.pack (R.logical xs v)‖ ≤
      xs.length*δ*‖R.pack v‖ := by
  induction xs generalizing v with
  | nil => simp [emit,logical_nil]
  | cons s xs ih =>
    obtain ⟨a⟩ := ok s List.mem_cons_self
    let u : Space E := fun i => R.target s i (v i)
    have tail := ih (fun i hi => ok i (List.mem_cons_of_mem _ hi)) u
    rw [show ‖R.pack u‖ = ‖R.pack v‖ from a.norm v] at tail
    rw [emit,List.flatMap_cons,← emit,eval_append,logical_cons,List.length_cons,Nat.cast_add,
      Nat.cast_one]
    apply (norm_sub_le_norm_sub_add_norm_sub _ (eval (emit gates xs) (R.pack u)) _).trans
    rw [← map_sub,LinearIsometryEquiv.norm_map]
    exact (add_le_add (a.joint pos v) tail).trans_eq (by ring)

theorem Checks.inverse (ok : R.Checks gates xs δ) (pos : 0 ≤ δ) (v : Space E) :
    ‖eval (reverse (emit gates xs)) (R.pack (R.logical xs v)) - R.pack v‖ ≤
      xs.length*δ*‖R.pack (R.logical xs v)‖ := by
  rw [eval_reverse,← (eval (emit gates xs)).norm_map (_ - _),map_sub,
    LinearIsometryEquiv.apply_symm_apply,norm_sub_rev,ok.unit]
  exact ok.error pos v

end Control
end Fourier.Staircase.Exchange.Array
