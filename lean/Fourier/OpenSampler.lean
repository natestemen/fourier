import Fourier.OpenDraw

/-!
# A reversible signed preparation of the unreduced assignments

The product register has independent star positions and a permutation
for each column. It is in bijection with the support of the assignment
wave. The proof works on every geometric seam with arbitrary endpoints.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Edge Contents Young DiagramWindow UnitGrid
variable {r q i j m k n : ℕ} {g : Geometry}

structure Sampler {α : Type} (v : α → ℂ) where
  Seed : Type
  finite : Fintype Seed
  encode : Seed → α
  injective : Function.Injective encode
  weight : Seed → ℝ
  at_seed : ∀ z, v (encode z) = (weight z : ℂ)
  outside : ∀ a ∉ Set.range encode, v a = 0
  mass : (∑ z, weight z ^ 2) = 1
  flat : ∀ z, (Fintype.card Seed : ℝ) * weight z ^ 2 = 1

namespace Sampler
variable {α β γ : Type} {u : α → ℂ} {v : β → ℂ} {w : γ → ℂ} (a : Sampler u) (b : Sampler v)

instance : Fintype a.Seed := a.finite

theorem at_ne (s : a.Seed) : u (a.encode s) ≠ 0 := by
  have h := a.flat s
  rw [a.at_seed]
  intro e
  rw [Complex.ofReal_eq_zero] at e
  simp [e] at h

def supportEquiv : a.Seed ≃ {x // u x ≠ 0} := by
  refine Equiv.ofBijective (fun z => ⟨a.encode z,a.at_ne z⟩) ⟨?_,?_⟩
  · intro z t e
    exact a.injective (congrArg Subtype.val e)
  · rintro ⟨y,h⟩
    obtain ⟨t,rfl⟩ : y ∈ Set.range a.encode := by_contra fun e => h (a.outside y e)
    exact ⟨t,rfl⟩

include a in
theorem normalized [Fintype α] : (∑ x, conj (u x) * u x) = 1 := by
  rw [← Complex.ofReal_one,← a.mass,Complex.ofReal_sum]
  symm
  refine Fintype.sum_of_injective _ a.injective _ _ ?_ ?_
  · intro z h
    rw [a.outside _ h,mul_zero]
  · intro z
    rw [a.at_seed,Complex.conj_ofReal,sq,Complex.ofReal_mul]

def pair (e : α × β ≃ γ) (h : ∀ x y, w (e (x,y)) = u x * v y) : Sampler w where
  Seed := a.Seed × b.Seed
  finite := inferInstance
  encode z := e (a.encode z.1,b.encode z.2)
  injective := fun _ _ he => Prod.ext (a.injective (congrArg Prod.fst (e.injective he)))
    (b.injective (congrArg Prod.snd (e.injective he)))
  weight z := a.weight z.1 * b.weight z.2
  at_seed z := by rw [h,a.at_seed,b.at_seed,Complex.ofReal_mul]
  outside := by
    intro z hz
    obtain ⟨⟨x,y⟩,rfl⟩ := e.surjective z
    rw [h]
    by_cases hx : x ∈ Set.range a.encode
    · obtain ⟨p,rfl⟩ := hx
      have hy : y ∉ Set.range b.encode := by
        rintro ⟨q,rfl⟩; exact hz ⟨(p,q),rfl⟩
      rw [b.outside _ hy,mul_zero]
    · rw [a.outside _ hx,zero_mul]
  mass := by
    rw [Fintype.sum_prod_type]
    simp only [mul_pow,← Finset.mul_sum,b.mass,mul_one,a.mass]
  flat z := by
    rw [Fintype.card_prod,Nat.cast_mul,mul_pow,mul_mul_mul_comm,a.flat,b.flat,mul_one]

end Sampler
namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

def sampler : Sampler (x.assignment s hj) where
  Seed := x.Choices s hj
  finite := inferInstance
  encode := x.record s hj
  injective := x.record_injective s hj
  weight := x.weight s hj
  at_seed := x.assignment_record s hj
  outside := x.assignment_outside s hj
  mass := x.weight_mass s hj
  flat := x.weight_square s hj

end ColumnStart

variable (s : g.Opposite r q)

private def shiftSampler (e : m = n) (f : Young.Cut.Mask m k → ℂ) (a : Sampler f) :
    Sampler (rebase e f) := by subst n; exact a

def firstSampler (hj : j < q) (y : g.Seam r q j) : Sampler (firstMask s hj y) :=
  let x := g.openSeam r hj y
  shiftSampler (x.rank_eq hj) _ (x.sampler s hj)

private def finalSampler (e : k = 0) (f : Young.Cut.Mask m k → ℂ)
    (h : ∀ a, f a = 1) : Sampler f := by
  subst k
  exact {
    Seed := Unit
    finite := inferInstance
    encode := fun _ => ()
    injective := fun _ _ _ => Subsingleton.elim _ _
    weight := fun _ => 1
    at_seed := fun _ => by simp [h]
    outside := fun a ha => (ha ⟨(),Subsingleton.elim (α := Unit) _ a⟩).elim
    mass := by simp
    flat := by simp
  }

def futureSampler : {j : ℕ} → (hj : j ≤ q) → (y : g.Seam r q j) → Sampler (future s hj y)
  | j, hj, y =>
    if lt : j < q then
      Sampler.pair (futureSampler lt (following s lt y)) (firstSampler s lt y)
        (g.joinMask lt) (future_first s lt y)
    else
      finalSampler (show g.rest q j = 0 by rw [show j = q by omega,g.rest_end])
        _ (fun a => by rw [future,dif_neg lt])
termination_by j _ _ => q-j
decreasing_by omega

theorem future_open_norm (hj : j ≤ q) (y : g.Seam r q j) :
    (∑ b, conj (future s hj y b) * future s hj y b) = 1 :=
  (futureSampler s hj y).normalized

namespace Inbound
variable (x : g.OpenInput r q)

def sampler : Sampler (raw s x) := futureSampler s (Nat.zero_le q) (g.firstSeam r q x)

theorem raw_norm : (∑ b, conj (raw s x b) * raw s x b) = 1 :=
  (sampler s x).normalized

theorem matching_norm :
    (∑ b, conj (normalizedMatching s x b) * normalizedMatching s x b) = (multiplicity x : ℂ) := by
  simp only [shuffle_formula,map_mul,scale_conj,mul_mul_mul_comm (scale x 0) _ (scale x 0),
    scale_sq,← Finset.mul_sum,raw_norm,mul_one]

end Inbound
end Fourier.RectangleSchedule.Geometry
