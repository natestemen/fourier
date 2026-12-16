import Fourier.SeedSandwich
import Fourier.FiniteExterior

/-!
# Paying for both signed transfers

The particle capacity includes inert lanes. The seed width is public,
even when different branches have different numbers of live particles.
Both transfers are exact Clifford+T words. The only wedge error is the
norm of two discarded collision components.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.CliffordT.Antisym
open Boolean.Arithmetic.Transfer Exterior Exterior.Seed FiniteExterior Hybrid
variable (a : Plan) {h q : ℕ}

def seedBits := 40*a.D

theorem levels (cap : 2^h ≤ a.K) : h ≤ a.f := by
  have v : a.K+1 ≤ 2^a.f := Layout.ceilLog_cover _
  exact (Nat.pow_le_pow_iff_right (by decide : 1 < 2)).mp (by omega)

theorem precision (cap : 2^h ≤ a.K) : 2*h+2*a.b ≤ seedBits a := by
  have := levels a cap
  have := a.width_bound
  have := a.b_bound
  unfold seedBits
  omega

theorem slots (cap : 2^h ≤ a.K) :
    2*(prepare h (seedBits a)).length ≤ 200000*a.K*a.D^3 ∧
    wires h (seedBits a) ≤ 1100*a.K*a.D^3 := by
  have hd := a.size_pos
  have hk := a.positive
  have z := (levels a cap).trans a.width_bound
  have t := Nat.mul_le_mul (Nat.mul_le_mul cap (Nat.pow_le_pow_left z 2))
    (show 17*seedBits a+1 ≤ 681*a.D by unfold seedBits; omega)
  have v := Nat.mul_le_mul_right (seedBits a) cap
  have b := Nat.mul_le_mul_right (seedBits a) (show 2^h+1 ≤ 2*a.K by omega)
  have m := Nat.mul_le_mul_left a.K (Nat.pow_le_pow_right hd (by decide : 1 ≤ 3))
  rw [pow_one] at m
  have o : 1 ≤ a.K*a.D := Nat.mul_le_mul hk hd
  have l := price h (seedBits a)
  have u := size h (seedBits a)
  unfold Boolean.Arithmetic.Transfer.width bank at l u
  unfold seedBits at t v b l u ⊢
  constructor <;> linarith only [l,u,t,v,b,o,m]

theorem budget :
    (a.K*a.particleError + a.S*a.δ) + 2*((2:ℝ)^a.b)⁻¹ ≤ tol a.r := by
  have z : 1 ≤ a.f := by
    have v : a.K+1 ≤ 2^a.f := Layout.ceilLog_cover _
    by_contra! he
    rw [show a.f = 0 by omega,pow_zero] at v
    have := a.positive
    omega
  have m : 1 ≤ (a.K:ℝ)*a.f := by exact_mod_cast Nat.mul_le_mul a.positive z
  have b := mul_le_mul_of_nonneg_right m (show 0 ≤ a.u from tol_nonneg _)
  have t := a.total
  push_cast at t
  have e : ((2:ℝ)^a.b)⁻¹ = a.u := (one_div _).symm
  rw [e]
  linarith only [b,t,show 0 ≤ a.u from tol_nonneg _]

theorem compiled (cap : 2^h ≤ a.K) (fit : wires h (seedBits a) ≤ q)
    {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
    (e : α ↪o Codeword (seedBits a)) (f : β ↪o Codeword (seedBits a))
    (G : Circuit q) {U : Matrix β α ℂ} (hU : Uᴴ * U = 1)
    (middle : ∀ z : Space (Basis (Codeword (seedBits a)) (2^h) × (Fin (2^h) → α)),
      dist (eval G (tuples fit e z)) (tuples fit f (along U z)) ≤
        (a.K*a.particleError + a.S*a.δ) * ‖z‖)
    (x : Space (Basis α (2^h))) :
    dist (eval (sandwich fit G) (input fit e x))
      (input fit f ((compound (2^h) U).toEuclideanLin x)) ≤ tol a.r * ‖x‖ ∧
    (sandwich fit G).length ≤ 200000*a.K*a.D^3 + G.length := by
  have pos : 0 ≤ (a.K:ℝ)*a.particleError + a.S*a.δ := by
    unfold Plan.particleError Plan.launchError Plan.u Plan.δ tol
    positivity
  constructor
  · exact (error_bound fit e f G hU (precision a cap) pos middle x).trans
      (mul_le_mul_of_nonneg_right (budget a) (norm_nonneg _))
  · rw [length]
    exact Nat.add_le_add_right (slots a cap).1 _

end Fourier.CliffordT.Antisym
