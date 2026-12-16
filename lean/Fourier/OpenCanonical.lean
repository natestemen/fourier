import Fourier.OpenSort

/-!
# A normalized preparation with the old column names removed

In the sorted register the actual signed shuffle is the tensor product
of the desired matching coefficient and a separately normalized
character state. Thus clearing the old permutations is independent of
the selected matching, including for complex superpositions.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Edge Contents Young DiagramWindow UnitGrid Strip
variable {r q i j m k n : ℕ} {g : Geometry}
  (s : g.Opposite r q) (x : g.OpenInput r q)
  (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

def namesWave (τ : (colors x).Names) : ℂ :=
  (d.character ((colors x).relabel τ) : ℂ) / scale x 0

private theorem char_mass (p : GroupN n) :
    (d.character p : ℂ) * (d.character p : ℂ) = 1 := by
  have e : d.character p = d.character p⁻¹ := by cases d <;> simp [Orientation.character]
  rw [← Complex.ofReal_mul,← Complex.ofReal_one]
  exact congrArg Complex.ofReal ((congrArg (d.character p * ·) e).trans
    (Young.Cut.character_cancel d p))

theorem names_norm :
    (∑ τ, conj (namesWave x d τ) * namesWave x d τ) = 1 := by
  simp only [namesWave,map_div₀,Complex.conj_ofReal,scale_conj,div_mul_div_comm,char_mass,
    Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  rw [show Fintype.card (colors x).Names = multiplicity x from OldNames.number (runs x) rfl,
    ← scale_sq,mul_one_div,div_self (mul_ne_zero (scale_ne x) (scale_ne x))]

theorem raw_live (b : g.Pending q 0) : raw s x b ≠ 0 ↔ assignment s x b ≠ 0 := by
  rw [← raw_eq,mul_ne_zero_iff]
  exact and_iff_right (scale_ne x)

def liveEquiv : (sampler s x).Seed ≃ Live s x :=
  (sampler s x).supportEquiv.trans (Equiv.subtypeEquivRight (raw_live s x))

theorem liveEquiv_encode (z : (sampler s x).Seed) :
    (liveEquiv s x z).val = (sampler s x).encode z := rfl

include uniform in
def splitDraw : (sampler s x).Seed ≃ Sorted s x × (colors x).Names :=
  (liveEquiv s x).trans (removeNames s x d uniform)

include uniform in
theorem sorted_tensor (z : Sorted s x × (colors x).Names) :
    raw s x ((removeNames s x d uniform).symm z).val =
      normalizedMatching s x z.1.val.val * namesWave x d z.2 := by
  rw [shuffle_formula,namesWave,← raw_eq,← raw_eq,
    Linked.amplitude s x d uniform (removeNames_link s x d uniform z)]
  field_simp [scale_ne]

include uniform in
theorem split_tensor (z : Sorted s x × (colors x).Names) :
    ((sampler s x).weight ((splitDraw s x d uniform).symm z) : ℂ) =
      normalizedMatching s x z.1.val.val * namesWave x d z.2 := by
  rw [← (sampler s x).at_seed,← liveEquiv_encode,splitDraw,Equiv.symm_trans_apply,
    Equiv.apply_symm_apply,sorted_tensor s x d uniform]

include uniform in
theorem sorted_norm :
    (∑ b : Sorted s x, conj (normalizedMatching s x b.val.val) *
      normalizedMatching s x b.val.val) = 1 := by
  have h : (∑ z, conj (((sampler s x).weight z : ℝ) : ℂ) *
      ((sampler s x).weight z : ℂ)) = 1 := by
    simp only [Complex.conj_ofReal,← sq,← Complex.ofReal_pow,← Complex.ofReal_sum,
      (sampler s x).mass,Complex.ofReal_one]
  rw [← h, ← Equiv.sum_comp (splitDraw s x d uniform).symm,Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun a _ => ?_
  simp only [split_tensor s x d uniform,map_mul,
    mul_mul_mul_comm (conj (normalizedMatching s x _)) _ (normalizedMatching s x _),
    ← Finset.mul_sum,names_norm,mul_one]

include uniform in
theorem draw_card :
    Fintype.card (sampler s x).Seed = Fintype.card (Sorted s x) * multiplicity x := by
  rw [Fintype.card_congr (splitDraw s x d uniform),Fintype.card_prod]
  exact congrArg (_ * ·) (OldNames.number (runs x) rfl)

include uniform in
theorem sorted_flat (a : Sorted s x) :
    (Fintype.card (Sorted s x) : ℂ) *
      (conj (normalizedMatching s x a.val.val) * normalizedMatching s x a.val.val) = 1 := by
  let z := (splitDraw s x d uniform).symm (a,1)
  have h : (Fintype.card (sampler s x).Seed : ℂ) *
      (conj ((sampler s x).weight z : ℂ) * ((sampler s x).weight z : ℂ)) = 1 := by
    rw [Complex.conj_ofReal,← sq]
    exact_mod_cast (sampler s x).flat z
  dsimp only [z] at h
  rw [draw_card s x d uniform,Nat.cast_mul,split_tensor s x d uniform,map_mul,
    mul_mul_mul_comm (conj (normalizedMatching s x a.val.val)) _ (normalizedMatching s x a.val.val)] at h
  simp only [namesWave,map_div₀,scale_conj,Complex.conj_ofReal,div_mul_div_comm,char_mass,
    ← scale_sq] at h
  field_simp [scale_ne] at h
  simpa only [mul_assoc] using h

include uniform in
theorem unprepare_names (a : Sorted s x) :
    (∑ τ, conj (namesWave x d τ) *
      ((sampler s x).weight ((splitDraw s x d uniform).symm (a,τ)) : ℂ)) =
      normalizedMatching s x a.val.val := by
  simp only [split_tensor s x d uniform,mul_left_comm _ (normalizedMatching s x a.val.val),
    ← Finset.mul_sum,names_norm,mul_one]

end Fourier.RectangleSchedule.Geometry.Inbound
