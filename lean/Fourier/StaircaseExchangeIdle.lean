import Fourier.StaircaseCauchyMixed

/-!
# The inactive port of the public walk

A lone star with exterior degree zero has a one-dimensional input
and the same one-dimensional output. It supplies a normalized
placeholder for a masked cell. We count the full synthesis error on
every such use.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware.Idle
open CliffordT Exterior FiniteExterior Staircase.Cauchy Far

abbrev Blank := Option (Fin 0)

def single (a : Plan) : Fmm.Strict a Blank (Fin 0) where
  x := fun _ => 0
  y := Fin.elim0
  a := fun _ => 1
  b := Fin.elim0
  x_grid _ := by positivity
  y_grid j := Fin.elim0 j
  x_inj := by intro i j _;exact Subsingleton.elim _ _
  y_inj i := Fin.elim0 i
  disjoint _ j := Fin.elim0 j
  card := by simp [Blank]
  cap := by simpa [Blank] using a.positive
  a_pos _ := one_pos
  b_pos j := Fin.elim0 j
  a_sq i := by
    have e : Finset.univ.erase i = ∅ := Finset.eq_empty_of_forall_notMem fun j h =>
      (Finset.mem_erase.mp h).1 (Subsingleton.elim _ _)
    rw [e];simp
  b_sq j := Fin.elim0 j

def zero : Exterior.Basis Blank 0 := ⟨∅,rfl⟩

def vacuum : Space (Exterior.Basis Blank 0) := EuclideanSpace.basisFun _ ℂ zero

theorem unit : ‖vacuum‖ = 1 := by exact (EuclideanSpace.basisFun _ ℂ).norm_eq_one _

theorem degree_zero (U : Matrix Blank Blank ℂ) : compound 0 U = 1 := by
  ext i j
  have he : i = j := Subtype.ext
    ((Finset.card_eq_zero.mp i.property).trans (Finset.card_eq_zero.mp j.property).symm)
  subst j
  simp [compound]

theorem untouched (U : Matrix Blank Blank ℂ) (v : Space (Exterior.Basis Blank 0)) :
    (compound 0 U).toEuclideanLin v = v := by rw [degree_zero];simp

variable {a : Plan} {q : ℕ}
    (e : Deck.width a + Cauchy.scratch (Particle.Tagged.guarded a) ≤ q)

def standby : State (q+Deck.size a) :=
  Control.embed (Deck.initial (single a)) q
    (Antisym.sector a (Deck.fit e) (Star.cap (single a)) (Nat.zero_le _) vacuum)

theorem norm : ‖standby e‖ = 1 :=
  ((Control.embed (Deck.initial (single a)) q).norm_map _).trans
    ((Antisym.sector_norm a (Deck.fit e) (single a).cap (Nat.zero_le _) vacuum).trans unit)

private theorem same {V : Type} [MetricSpace V] {x y z : V} {a b : ℝ}
    (h : dist x y ≤ a*b) (e : y = z) (one : b = 1) : dist x z ≤ a := by
  rw [e,one,mul_one] at h;exact h

theorem pass (K : Synthesis.Routine) :
    dist (eval (Deck.physical K e) (standby e)) (standby e) ≤ tol a.r := by
  unfold standby
  refine same (Deck.exterior K e (single a) (Nat.zero_le _) vacuum) ?_ unit
  rw [untouched (single a).geom.matrix vacuum]

end Fourier.Staircase.Exchange.Hardware.Idle
