import Mathlib.Analysis.Normed.Group.Basic
import Mathlib.Topology.MetricSpace.Isometry
import Mathlib.Tactic.Ring

/-!
# Clean-error composition for the batched transform

This part of §6 of `docs/qft/routing/finite-resources.md` is independent
of the choice of Young basis. Take `E` to include *all* wires, auxiliary
storage and any reference system. The local error is a premise on the
promised vectors in this enlarged space. No premise refers to the
physical state between two calls.
-/

namespace Fourier.Hybrid

variable {E : Type*} [NormedAddCommGroup E]

/-- A physical circuit has a reversible isometric action on the whole
space. Its specification only has to work on a local promise. -/
structure Step (E : Type*) [NormedAddCommGroup E] where
  promise : E → Prop
  ideal : E → E
  physical : E ≃ᵢ E
  physical_zero : physical 0 = 0
  ideal_norm : ∀ x, promise x → ‖ideal x‖ = ‖x‖
  tolerance : ℝ
  nonneg : 0 ≤ tolerance
  accuracy : ∀ x, promise x → dist (physical x) (ideal x) ≤ tolerance * ‖x‖

/-- Execute the actual gates in chronological order on a single space. -/
def run : List (Step E) → E ≃ᵢ E
  | [] => IsometryEquiv.refl E
  | s :: ss => s.physical.trans (run ss)

def spec : List (Step E) → E → E
  | [], x => x
  | s :: ss, x => spec ss (s.ideal x)

/-- Every promise is checked on the ideal prefix, even for uncomputation. -/
def Valid : List (Step E) → E → Prop
  | [], _ => True
  | s :: ss, x => s.promise x ∧ Valid ss (s.ideal x)

def budget (ss : List (Step E)) : ℝ := (ss.map Step.tolerance).sum

theorem budget_nonneg (ss : List (Step E)) : 0 ≤ budget ss := by
  induction ss with
  | nil => simp [budget]
  | cons s ss ih =>
    simpa [budget] using add_nonneg s.nonneg ih

/-- For accounting, slots of a frame may be grouped together even when
interrupted by child calls. Only their scalar tolerances are reordered. -/
theorem groupedBudget {ss : List (Step E)} {groups : List (List (Step E))}
    (h : ss.Perm groups.flatten) : budget ss = (groups.map budget).sum := by
  unfold budget
  rw [(h.map Step.tolerance).sum_eq, List.map_flatten, List.sum_flatten, List.map_map]
  rfl

theorem budget_le_of_tolerances {ss : List (Step E)} {ξ : ℝ}
    (h : ∀ s ∈ ss, s.tolerance ≤ ξ) : budget ss ≤ ss.length * ξ := by
  have hh : ∀ x ∈ ss.map Step.tolerance, x ≤ ξ := by
    intro x hx
    obtain ⟨s, hs, rfl⟩ := List.mem_map.mp hx
    exact h s hs
  simpa only [budget, List.length_map, nsmul_eq_mul] using
    List.sum_le_card_nsmul (ss.map Step.tolerance) ξ hh

theorem run_zero (ss : List (Step E)) : run ss 0 = 0 := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    change run ss (s.physical 0) = 0
    rw [s.physical_zero, ih]

theorem run_norm (ss : List (Step E)) (x : E) : ‖run ss x‖ = ‖x‖ := by
  simpa [run_zero] using (run ss).isometry.dist_eq x 0

theorem spec_norm {ss : List (Step E)} {x : E} (h : Valid ss x) :
    ‖spec ss x‖ = ‖x‖ := by
  induction ss generalizing x with
  | nil => rfl
  | cons s ss ih =>
    change s.promise x ∧ Valid ss (s.ideal x) at h
    exact (ih h.2).trans (s.ideal_norm x h.1)

/-- The first replacement error travels through the entire physical
suffix, which preserves distance even on leaked workspace states. -/
theorem forward {ss : List (Step E)} {x : E} (h : Valid ss x) :
    dist (run ss x) (spec ss x) ≤ budget ss * ‖x‖ := by
  induction ss generalizing x with
  | nil =>
    change dist x x ≤ budget ([] : List (Step E)) * ‖x‖
    simp [budget]
  | cons s ss ih =>
    change s.promise x ∧ Valid ss (s.ideal x) at h
    change dist (run ss (s.physical x)) (spec ss (s.ideal x)) ≤ _
    calc
      _ ≤ dist (run ss (s.physical x)) (run ss (s.ideal x)) +
          dist (run ss (s.ideal x)) (spec ss (s.ideal x)) := dist_triangle _ _ _
      _ ≤ s.tolerance * ‖x‖ + budget ss * ‖s.ideal x‖ := by
        rw [(run ss).isometry.dist_eq]
        exact add_le_add (s.accuracy x h.1) (ih h.2)
      _ = _ := by simp [s.ideal_norm x h.1, budget, add_mul]

/-- The inverse circuit is judged on the exact image. Its error equals
the forward error, with no assumptions on any other inverse inputs. -/
theorem inverse_error (ss : List (Step E)) (x : E) :
    dist ((run ss).symm (spec ss x)) x = dist (run ss x) (spec ss x) := by
  rw [← (run ss).isometry.dist_eq ((run ss).symm (spec ss x)) x,
    (run ss).apply_symm_apply, dist_comm]

theorem adjoint {ss : List (Step E)} {x : E} (h : Valid ss x) :
    dist ((run ss).symm (spec ss x)) x ≤ budget ss * ‖x‖ := by
  rw [inverse_error]
  exact forward h

/-! ## The factor two in the channel estimate

Take `out x y` to mean the operator |x⟩⟨y| after any output processing
such as discarding work. The only required facts are additivity in
each argument and a trace-norm bound on *one* such operator. The
estimates below work for any reference dimension already included
in `E`. The independent proof in `Fourier.TraceChannel` uses the
operator-dual trace norm and a concrete partial trace.
-/

variable {F : Type*} [NormedAddCommGroup F]

structure Readout (E F : Type*) [NormedAddCommGroup E] [NormedAddCommGroup F] where
  out : E → E → F
  left : ∀ x y z, out (x - y) z = out x z - out y z
  right : ∀ x y z, out x (y - z) = out x y - out x z
  bound : ∀ x y, ‖out x y‖ ≤ ‖x‖ * ‖y‖

theorem Readout.change (B : Readout E F) (x x' y y' : E) :
    dist (B.out x y) (B.out x' y') ≤ dist x x' * ‖y‖ + ‖x'‖ * dist y y' := by
  refine (dist_triangle _ (B.out x' y) _).trans ?_
  simp only [dist_eq_norm_sub, ← B.left, ← B.right]
  exact add_le_add (B.bound _ _) (B.bound _ _)

/-- A sum of rank-one inputs, evaluated after a map on state vectors. -/
def output (B : Readout E F) (f : E → E) (pairs : List (E × E)) : F :=
  (pairs.map fun p => B.out (f p.1) (f p.2)).sum

/-- The total product of vector norms in a given decomposition. -/
def mass (pairs : List (E × E)) : ℝ := (pairs.map fun p => ‖p.1‖ * ‖p.2‖).sum

def Supported (ss : List (Step E)) (pairs : List (E × E)) : Prop :=
  ∀ p ∈ pairs, Valid ss p.1 ∧ Valid ss p.2

theorem sandwich (B : Readout E F) {ss : List (Step E)} {f g : E → E}
    (hf : ∀ x, Valid ss x → ‖f x‖ = ‖x‖)
    (hg : ∀ x, Valid ss x → ‖g x‖ = ‖x‖)
    (he : ∀ x, Valid ss x → dist (f x) (g x) ≤ budget ss * ‖x‖)
    {pairs : List (E × E)} (h : Supported ss pairs) :
    dist (output B f pairs) (output B g pairs) ≤ 2 * budget ss * mass pairs := by
  induction pairs with
  | nil => simp [output, mass]
  | cons p ps ih =>
    obtain ⟨hx, hy⟩ := h p List.mem_cons_self
    have ht : Supported ss ps := fun q hq => h q (List.mem_cons_of_mem _ hq)
    have one : dist (B.out (f p.1) (f p.2)) (B.out (g p.1) (g p.2)) ≤
        2 * budget ss * (‖p.1‖ * ‖p.2‖) := by
      calc
        _ ≤ dist (f p.1) (g p.1) * ‖f p.2‖ + ‖g p.1‖ * dist (f p.2) (g p.2) :=
          B.change _ _ _ _
        _ ≤ budget ss * ‖p.1‖ * ‖p.2‖ + ‖p.1‖ * (budget ss * ‖p.2‖) := by
          rw [hf _ hy, hg _ hx]
          exact add_le_add (mul_le_mul_of_nonneg_right (he _ hx) (norm_nonneg _))
            (mul_le_mul_of_nonneg_left (he _ hy) (norm_nonneg _))
        _ = _ := by ring
    simp only [output, mass, List.map_cons, List.sum_cons, mul_add] at ih ⊢
    rw [dist_eq_norm_sub, add_sub_add_comm]
    rw [dist_eq_norm_sub] at one
    have tail := ih ht
    rw [dist_eq_norm_sub] at tail
    exact (norm_add_le _ _).trans (add_le_add one tail)

/-- The channel estimate on every decomposition of trace weight at most
one, including nonsymmetric inputs and a reference. -/
theorem channel (B : Readout E F) {ss : List (Step E)} {pairs : List (E × E)}
    (h : Supported ss pairs) (hm : mass pairs ≤ 1) :
    dist (output B (run ss) pairs) (output B (spec ss) pairs) ≤ 2 * budget ss := by
  have H := sandwich B (f := run ss) (g := spec ss) (fun x _ => run_norm ss x)
    (fun _ hx => spec_norm hx) (fun _ hx => forward hx) h
  exact H.trans (mul_le_of_le_one_right (mul_nonneg zero_le_two (budget_nonneg ss)) hm)

/-- The same bound for inverse inputs from the ideal output image. -/
theorem channel_adjoint (B : Readout E F) {ss : List (Step E)} {pairs : List (E × E)}
    (h : Supported ss pairs) (hm : mass pairs ≤ 1) :
    dist (output B ((run ss).symm ∘ spec ss) pairs) (output B id pairs) ≤ 2 * budget ss := by
  have hi : ∀ x, Valid ss x → ‖(run ss).symm (spec ss x)‖ = ‖x‖ := by
    intro x hx
    rw [← run_norm ss ((run ss).symm (spec ss x)), (run ss).apply_symm_apply, spec_norm hx]
  have H := sandwich B (f := (run ss).symm ∘ spec ss) (g := id) hi
    (fun _ _ => rfl) (fun _ hx => adjoint hx) h
  exact H.trans (mul_le_of_le_one_right (mul_nonneg zero_le_two (budget_nonneg ss)) hm)

end Fourier.Hybrid
