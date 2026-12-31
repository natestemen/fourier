import Fourier.StaircaseCauchyCoherent

/-!
# Two physical banks for opposite directions at one public slot

The first bank runs the forward word and the second its adjoint.
Both are present regardless of the direction requested in a sector.
The tensor formula is proved on the literal placed Clifford words.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware.Duplex
open CliffordT Staircase.Cauchy

variable {l r : ℕ}

def back (l r : ℕ) : Fin r ↪ Fin (l+r) :=
  ⟨Fin.natAdd l,Fin.natAdd_injective _ _⟩

def pair (x : State l) (y : State r) : State (l+r) :=
  WithLp.toLp 2 (fun b => x (b ∘ Control.front l r) * y (b ∘ back l r))

theorem pair_at (x : State l) (y : State r) (u : Bits l) (v : Bits r) :
    pair x y (Fin.append u v) = x u * y v := by
  have e : Fin.append u v ∘ Control.front l r = u := funext fun _ => Fin.append_left _ _ _
  have f : Fin.append u v ∘ back l r = v := funext fun _ => Fin.append_right _ _ _
  simp only [pair,WithLp.ofLp_toLp,e,f]

theorem norm_pair (x : State l) (y : State r) : ‖pair x y‖ = ‖x‖*‖y‖ := by
  apply (sq_eq_sq₀ (norm_nonneg _) (by positivity)).mp
  rw [mul_pow,EuclideanSpace.norm_sq_eq,EuclideanSpace.norm_sq_eq,EuclideanSpace.norm_sq_eq,
    ← Equiv.sum_comp (Fin.appendEquiv l r) (fun b => ‖pair x y b‖^2),
    Fintype.sum_prod_type,Finset.sum_mul]
  apply Finset.sum_congr rfl
  intro u _
  rw [Finset.mul_sum]
  exact Finset.sum_congr rfl fun v _ => by
    change ‖pair x y (Fin.append u v)‖^2 = _
    rw [pair_at,norm_mul,mul_pow]

theorem dist_first (x z : State l) (y : State r) :
    dist (pair x y) (pair z y) = dist x z * ‖y‖ := by
  have eq : pair x y - pair z y = pair (x-z) y := by
    ext b
    simp [pair,sub_mul]
  rw [dist_eq_norm_sub,dist_eq_norm_sub,eq,norm_pair]

theorem dist_last (x : State l) (y z : State r) :
    dist (pair x y) (pair x z) = ‖x‖ * dist y z := by
  have eq : pair x y - pair x z = pair x (y-z) := by
    ext b
    simp [pair,mul_sub]
  rw [dist_eq_norm_sub,dist_eq_norm_sub,eq,norm_pair]

theorem disjoint (i : Fin l) (j : Fin r) : Control.front l r i ≠ back l r j := by
  simp [Control.front,back,Fin.ext_iff]
  omega

private theorem picked {n m : ℕ} (e : Fin n ↪ Fin m) (b : Bits m) (u : Bits n) :
    fill e b u ∘ e = u := funext (fill_apply e b u)

private theorem rest {n m k : ℕ} (e : Fin n ↪ Fin m) (f : Fin k ↪ Fin m)
    (h : ∀ i j, e i ≠ f j) (b : Bits m) (u : Bits n) :
    fill e b u ∘ f = b ∘ f := funext fun j => fill_outside e b u _ (fun ⟨i,eq⟩ => h i j eq)

theorem front_word (g : Circuit l) (x : State l) (y : State r) :
    eval (place (Control.front l r) g) (pair x y) = pair (eval g x) y := by
  ext b
  have e : slice (Control.front l r) b (pair x y) = y (b ∘ back l r) • x := by
    ext u
    simp only [slice,pair,WithLp.ofLp_toLp,picked,rest _ _ disjoint,
      PiLp.smul_apply,smul_eq_mul,mul_comm]
  rw [eval_place,e,map_smul]
  simp only [pair,WithLp.ofLp_toLp,PiLp.smul_apply,smul_eq_mul,mul_comm]

theorem back_word (g : Circuit r) (x : State l) (y : State r) :
    eval (place (back l r) g) (pair x y) = pair x (eval g y) := by
  ext b
  have e : slice (back l r) b (pair x y) = x (b ∘ Control.front l r) • y := by
    ext u
    simp only [slice,pair,WithLp.ofLp_toLp,picked,rest _ _ (fun i j => (disjoint j i).symm),
      PiLp.smul_apply,smul_eq_mul]
  rw [eval_place,e,map_smul]
  rfl

def applyBoth (g : Circuit l) (h : Circuit r) : Circuit (l+r) :=
  place (Control.front l r) g ++ place (back l r) h

theorem action (g : Circuit l) (h : Circuit r) (x : State l) (y : State r) :
    eval (applyBoth g h) (pair x y) = pair (eval g x) (eval h y) := by
  rw [applyBoth,eval_append,front_word,back_word]

theorem price (g : Circuit l) (h : Circuit r) :
    (applyBoth g h).length = g.length + h.length := by simp [applyBoth]

theorem error {x z : State l} {y w : State r} {g : Circuit l} {h : Circuit r}
    {δ ε : ℝ} (f : dist (eval g x) z ≤ δ*‖x‖) (s : dist (eval h y) w ≤ ε*‖y‖)
    (unit : ‖z‖ = ‖x‖) :
    dist (eval (applyBoth g h) (pair x y)) (pair z w) ≤ (δ+ε)*‖pair x y‖ := by
  rw [action,norm_pair]
  apply (dist_triangle _ (pair z (eval h y)) _).trans
  rw [dist_first,dist_last,LinearIsometryEquiv.norm_map,unit]
  exact (add_le_add (mul_le_mul_of_nonneg_right f (norm_nonneg _))
    (mul_le_mul_of_nonneg_left s (norm_nonneg _))).trans_eq (by ring)

end Fourier.Staircase.Exchange.Hardware.Duplex
