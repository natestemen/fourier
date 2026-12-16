import Fourier.PanelGauge

/-!
# Transposition intertwines Young action with the sign twist

Both directions of the gauge use the lexicographic order of the
same physical boxes. The interval theorem includes an arbitrary
earlier prefix and a later spectator suffix.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel.Gauge
open Contents Equiv TransposeBranch Word Strip

variable {n d k : ℕ} {B : Shape n}

theorem generator_transpose (S T : Tableau B) (i j : Fin n) (adj : i.val+1 = j.val) :
    generator (shape B) i j ((tableaux B) S) ((tableaux B) T) =
      if S = T then -generator B i j S T else generator B i j S T := by
  by_cases eq : S = T
  · subst T
    rw [if_pos rfl]
    have a := generator_axial adj ((tableaux B) S)
    rw [eigen_transpose,eigen_transpose,show -eigen B S j - -eigen B S i =
      -(eigen B S j - eigen B S i) by ring,mul_neg] at a
    have b := generator_axial adj S
    apply mul_right_cancel₀ (right_ne_zero_of_mul (show
      generator B i j S S * (eigen B S j - eigen B S i) ≠ 0 by rw [b];exact one_ne_zero))
    rw [neg_mul,b]
    exact (by linarith only [a])
  · have word : eigen (shape B) ((tableaux B) T) = flip i j (eigen (shape B) ((tableaux B) S)) ↔
        eigen B T = flip i j (eigen B S) := by
      simp [funext_iff,Word.flip]
    have g : gap i j (eigen (shape B) ((tableaux B) S)) = -gap i j (eigen B S) := by
      simp [gap];ring
    simp only [generator,Matrix.of_apply,(tableaux B).injective.eq_iff,if_neg eq,word,g,mix_neg]

def sign (p : GroupN n) : ℂ := ((Perm.sign p : ℤ) : ℂ)

theorem sign_mul (p q : GroupN n) : sign (p*q) = sign p * sign q := by
  simp [sign]

theorem sign_sq (p : GroupN n) : sign p * sign p = 1 := by
  rcases Int.units_eq_one_or (Perm.sign p) with h|h <;> simp [sign,h]

def Twist (d : ℕ) (B : Shape n) (p : GroupN n) : Prop := ∀ S T : Tableau B,
    phase d (tableaux B S) * ((representation n).rep (shape B) p (tableaux B S) (tableaux B T) : ℂ) =
      sign p * ((representation n).rep B p S T : ℂ) * phase d (tableaux B T)

theorem twist_swap (B : Shape n) (i j : Fin n) (adj : i.val+1 = j.val)
    (lo : d ≤ i.val) : Twist d B (swap i j) := by
  intro S T
  rw [representation_swap _ _ _ adj,representation_swap _ _ _ adj,
    generator_transpose _ _ _ _ adj,sign,Perm.sign_swap (show i ≠ j by omega)]
  by_cases eq : S = T
  · subst T
    simp [mul_comm]
  rw [if_neg eq]
  by_cases zero : generator B i j S T = 0
  · simp [zero]
  have ex (a : Fin n) : ((tableaux B) S).box a = ((tableaux B) T).box (swap i j a) :=
    congrArg Prod.swap (generator_support adj S T eq zero a)
  rw [phase_swap d ((tableaux B) S) ((tableaux B) T) i j adj lo ex]
  simp [mul_comm]

theorem twist_one (d : ℕ) (B : Shape n) : Twist d B 1 := by
  intro S T
  simp only [(representation _).one,Matrix.one_apply,(tableaux B).injective.eq_iff,sign]
  by_cases same : S = T <;> simp [same]

theorem twist_mul {p q : GroupN n} (hp : Twist d B p) (hq : Twist d B q) :
    Twist d B (p*q) := by
  intro S T
  rw [(representation _).mul,(representation _).mul,Matrix.mul_apply,Matrix.mul_apply,
    ← Equiv.sum_comp (tableaux B),sign_mul,Complex.ofReal_sum,Complex.ofReal_sum]
  simp only [Complex.ofReal_mul,Finset.mul_sum,Finset.sum_mul]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [← mul_assoc,hp,mul_assoc,hq]
  ring

theorem twist_full (B : Shape n) (p : GroupN n) : Twist 0 B p := by
  induction p using PermLift.induction with
  | one => exact twist_one _ _
  | step p i j adj ih => exact twist_mul ih (twist_swap B i j adj (Nat.zero_le _))

theorem twist_interval (B : Shape n) (I : Interval n k) (p : GroupN k)
    (lo : ∀ i, d ≤ (I.slot i).val) : Twist d B (I.embed p) := by
  induction p using PermLift.induction with
  | one => rw [map_one]; exact twist_one _ _
  | step p i j adj ih =>
    rw [map_mul,Interval.embed_swap]
    exact twist_mul ih (twist_swap B _ _ (I.adj i j adj) (lo i))

theorem twist_plan (B : Shape n) (P : Plan n) (lo : d ≤ P.a) : Twist d B P.perm :=
  twist_interval B P.interval _ fun i => lo.trans (Nat.le_add_right _ i.val)

theorem plan_sign (P : Plan n) : sign P.perm = (-1 : ℂ) ^ (P.x * P.y) := by
  rw [sign,P.sign]
  erw [Units.val_pow_eq_pow_val,Int.cast_pow,Units.val_neg,Units.val_one,
    Int.cast_neg,Int.cast_one]

def forward (d : ℕ) (B : Shape n) (u : Tableau (shape B) → ℂ) (S : Tableau B) :=
  phase d (tableaux B S) * u (tableaux B S)

def backward (d : ℕ) (B : Shape n) (u : Tableau B → ℂ) (S : Tableau (shape B)) :=
  phase d S * u ((tableaux B).symm S)

theorem forward_backward (u : Tableau B → ℂ) : forward d B (backward d B u) = u := by
  funext S
  simp only [forward,backward,Equiv.symm_apply_apply,← mul_assoc,phase_mul,one_mul]

theorem backward_forward (u : Tableau (shape B) → ℂ) : backward d B (forward d B u) = u := by
  funext S
  simp only [forward,backward,Equiv.apply_symm_apply,← mul_assoc,phase_mul,one_mul]

theorem intertwine {p : GroupN n} (hp : Twist d B p) (u : Tableau (shape B) → ℂ) :
    forward d B (acts (shape B) p u) = sign p • acts B p (forward d B u) := by
  funext S
  rw [forward,acts,← Equiv.sum_comp (tableaux B),Pi.smul_apply,smul_eq_mul,acts,
    Finset.mul_sum,Finset.mul_sum]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [← mul_assoc,hp,forward]
  ring

end Fourier.Young.Cut.Panel.Gauge
