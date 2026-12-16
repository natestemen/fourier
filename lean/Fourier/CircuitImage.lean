import Fourier.CliffordExecution

/-!
# From an encoded operator error to a chronological gate certificate

For a word on the shared tape, execute every gate literally. At the
word boundary insert one proof step with empty physical word. Its ideal
map corrects the exact image of the clean input, and its error is the
operator error of this word. Charging one extra unit at each boundary
avoids assigning a gate price by the semantics of a circuit.
-/

noncomputable section
namespace Fourier.CliffordT
open Hybrid ContinuousLinearMap
open scoped InnerProduct

variable {D : Type*} [NormedAddCommGroup D] [InnerProductSpace ℂ D] [CompleteSpace D]
    {q : ℕ} {L H K : D →ₗᵢ[ℂ] State q}

theorem Realizes.append {price : Step (State q) → ℕ} {ss ts : List (Step (State q))}
    {ws zs : List (Circuit q)} (h : Realizes price ss ws) (g : Realizes price ts zs) :
    Realizes price (ss ++ ts) (ws ++ zs) := by
  induction h with
  | nil => exact g
  | cons a _ ih => exact .cons a ih

def CorrectOn (L H : D →ₗᵢ[ℂ] State q) (ss : List (Step (State q))) :=
  ∀ x, Valid ss (L x) ∧ spec ss (L x) = H x

omit [CompleteSpace D] in
theorem CorrectOn.trans {ss ts : List (Step (State q))}
    (a : CorrectOn L H ss) (b : CorrectOn H K ts) :
    CorrectOn L K (ss ++ ts) := by
  intro x
  obtain ⟨u,e⟩ := a x
  have h := b x
  rw [← e] at h
  clear a b e
  generalize L x = y at *
  induction ss generalizing y with
  | nil => exact h
  | cons g gs ih =>
    have t := ih _ u.2 h
    exact ⟨⟨u.1,t.1⟩,t.2⟩

structure Slot (L H : D →ₗᵢ[ℂ] State q) where
  word : Circuit q
  error : ℝ
  nonneg : 0 ≤ error
  clean : ∀ x, dist (eval word (L x)) (H x) ≤ error * ‖x‖

namespace Slot
variable (a : Slot L H)

def actual := (eval a.word).toLinearIsometry.comp L

def corrector : State q →ₗ[ℂ] State q :=
  H.toLinearMap.comp ((a.actual.toContinuousLinearMap)†).toLinearMap

theorem correct_at (x : D) : a.corrector (a.actual x) = H x := by
  have h : ((a.actual.toContinuousLinearMap)†) (a.actual x) = x :=
    DFunLike.congr_fun a.actual.adjoint_comp_self x
  exact congrArg H h

def boundary : Step (State q) where
  promise y := y ∈ LinearMap.range a.actual.toLinearMap
  ideal := a.corrector
  physical := IsometryEquiv.refl _
  physical_zero := rfl
  ideal_norm := by
    rintro _ ⟨x,rfl⟩
    change ‖a.corrector (a.actual x)‖ = ‖a.actual x‖
    rw [correct_at,H.norm_map,a.actual.norm_map]
  tolerance := a.error
  nonneg := a.nonneg
  accuracy := by
    rintro _ ⟨x,rfl⟩
    change dist (a.actual x) (a.corrector (a.actual x)) ≤ a.error * ‖a.actual x‖
    rw [correct_at,a.actual.norm_map]
    exact a.clean x

def trace := steps a.word ++ [a.boundary]
def words := (a.word.map fun g => [g]) ++ [[]]

theorem realizes : Realizes (fun _ => 1) a.trace a.words :=
  (realizes_steps a.word).append (.cons ⟨Nat.zero_le _,fun _ => rfl⟩ .nil)

omit [CompleteSpace D] in
theorem literal : a.words.flatten = a.word := by
  simp [words]
  generalize a.word = gs
  induction gs <;> simp_all

theorem linear : ∀ t ∈ a.trace, LinearOnPromise t := by
  intro t h
  rcases List.mem_append.mp h with h|h
  · obtain ⟨g,_,rfl⟩ := List.mem_map.mp h
    exact g.step_linear
  · obtain rfl := List.mem_singleton.mp h
    exact ⟨LinearMap.range a.actual.toLinearMap,a.corrector,fun _ => Iff.rfl,fun _ _ => rfl⟩

theorem runs : CorrectOn L H a.trace := by
  refine CorrectOn.trans (H := a.actual) (fun x => ⟨valid_steps a.word _,spec_steps a.word _⟩) ?_
  exact fun x => ⟨⟨⟨x,rfl⟩,trivial⟩,a.correct_at x⟩

theorem cost_trace : cost (fun _ => 1) a.trace = a.word.length + 1 := by
  rw [trace,cost,List.map_append,List.sum_append]
  exact congrArg (· + 1) (cost_steps a.word)

theorem within {n p r : ℕ} (hr : 1 ≤ r) (h : a.error ≤ tol (slotBits n p r)) :
    Within n p a.trace r := by
  refine ⟨[a.boundary],steps a.word,List.perm_append_comm,hr,?_,?_⟩
  · intro t ht
    obtain rfl := List.mem_singleton.mp ht
    exact h
  intro t ht
  obtain ⟨g,_,rfl⟩ := List.mem_map.mp ht
  rfl

end Slot
end Fourier.CliffordT
