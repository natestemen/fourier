import Fourier.CarrierYoung
import Fourier.Covariance

/-!
# Concrete copy decomposition by Fourier analysis of an orbit

For any group action on ambient coordinates, Fourier transform its
orbit vectors. Holding a column fixed gives an intertwining family.
Inversion at the identity reconstructs the original vector. The
families need neither orthogonality nor a choice of multiplicity basis.
-/

noncomputable section
open scoped Classical
namespace Fourier.Carrier.Circuit
open Young Contents
variable {n : ℕ} {X Y : Type}
  (D : Action n X) (v : X → ℂ) {μ : Shape n}

structure Law (D : Action n X) : Prop where
  one : ∀ v, D 1 v = v
  mul : ∀ g h v, D g (D h v) = D (g*h) v

theorem young_law (A : Shape n) : Law (young A) :=
  ⟨applyYoung_one A,applyYoung_mul A⟩

theorem Law.restrict {m : ℕ} {D : Action n X} (h : Law D) (f : GroupN m →* GroupN n) :
    Law (fun g => D (f g)) := by
  constructor
  · intro u
    rw [map_one,h.one]
  · intro g h' u
    rw [map_mul,h.mul]

def orbit (q i : Tableau μ) (x : X) : ℂ :=
  fourier n (fun g => D g v x) ⟨μ,i,q⟩

def scale (μ : Shape n) : ℂ :=
  (Real.sqrt ((Fintype.card (Tableau μ) : ℝ) / n.factorial) : ℂ)

theorem orbit_sum (q i : Tableau μ) :
    orbit D v q i =
      ∑ g : GroupN n, (scale μ * ((representation n).rep μ g i q : ℂ)) • D g v := by
  funext x
  simp only [orbit,fourier_apply,Complex.ofReal_mul,scale,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul]

theorem orbit_copy (h : Law D) (q : Tableau μ) : Intertwines D (orbit D v q) := by
  intro p i
  simp only [orbit_sum,map_sum,map_smul,h.mul]
  rw [← Equiv.sum_comp (Equiv.mulLeft p⁻¹)]
  simp only [Equiv.coe_mulLeft, mul_inv_cancel_left, (representation n).mul,
    (representation n).inv, Matrix.mul_apply, Matrix.transpose_apply, Complex.ofReal_sum,
    Complex.ofReal_mul,Finset.mul_sum,Finset.sum_smul,Finset.smul_sum,smul_smul]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun j _ => Finset.sum_congr rfl fun g _ => ?_
  congr 1
  ring

abbrev Index (n : ℕ) := Σ μ : Shape n, Tableau μ

def piece (a : Index n) := scale a.1 • orbit D v a.2 a.2

theorem expand (h : Law D) : v = ∑ a, piece D v a := by
  funext x
  have eq := inverse_formula (fourier n (fun g => D g v x)) 1
  rw [LinearEquiv.symm_apply_apply,h.one] at eq
  rw [eq,Fintype.sum_sigma,Finset.sum_apply,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun κ _ => ?_
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Fintype.sum_eq_single i]
  · simp only [piece,scale,Pi.smul_apply,smul_eq_mul,orbit,(representation n).one,
      Matrix.one_apply_eq,mul_one]
  intro j ne
  simp [(representation n).one,Ne.symm ne]

end Fourier.Carrier.Circuit
