import Fourier.OpenSampler

/-!
# Sorting the unmatched names in each old column

The redundant part of a full shuffle is a product of permutation
registers. Their exact content can be read back from the physical
mask by ordering the preimages of the unmatched names.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Inbound
open Edge Contents Young DiagramWindow UnitGrid Strip
variable {r q i j m k n : ℕ} {g : Geometry}
  (s : g.Opposite r q) (x : g.OpenInput r q)
  (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

abbrev Live := {b : g.Pending q 0 // assignment s x b ≠ 0}

def preimage (b : Young.Cut.Mask m k) := image (Young.Cut.base b)⁻¹

theorem preimage_wire (b : Young.Cut.Mask m k) (t : ℕ) : preimage b (wire b t) = t := by
  rw [preimage,wire,← image_mul,inv_mul_cancel,image_id];rfl

theorem wire_preimage (b : Young.Cut.Mask m k) (t : ℕ) : wire b (preimage b t) = t := by
  rw [preimage,wire,← image_mul,mul_inv_cancel,image_id];rfl

def positions (b : g.Pending q 0) (i : Fin q) (j : Fin ((colors x).length i)) : ℕ :=
  preimage b (((colors x).band i).slot j).val

theorem pos_injective (b : g.Pending q 0) (i : Fin q) :
    Function.Injective (positions x b i) := by
  intro a c he
  exact ((colors x).band i).inj (Fin.ext (image_injective (Young.Cut.base b)⁻¹ he))

def Ordered (b : g.Pending q 0) := ∀ i, StrictMono (positions x b i)

abbrev Sorted := {b : Live s x // Ordered x b.val}

def Linked (τ : (colors x).Names) (b c : g.Pending q 0) : Prop :=
  wire b = image ((colors x).relabel τ) ∘ wire c

theorem Linked.unique {τ : (colors x).Names} {b c a : g.Pending q 0}
    (h : Linked x τ b c) (e : Linked x τ b a) : c = a := by
  apply wire_injective
  exact funext fun t => image_injective _ (congrFun (h.symm.trans e) t)

theorem Linked.move {τ : (colors x).Names} {b c : g.Pending q 0}
    (h : Linked x τ b c) (i : Fin q) : positions x c i = positions x b i ∘ τ i := by
  funext j
  apply image_injective (Young.Cut.base b)
  change wire b (positions x c i j) = wire b (positions x b i (τ i j))
  rw [positions,positions,wire_preimage]
  change wire b = _ at h
  rw [h,Function.comp_apply,wire_preimage,image_at,Young.Cut.Panel.Colors.on_band]

include uniform in
theorem linked_exists (τ : (colors x).Names) (b : Live s x) :
    ∃ c : Live s x, Linked x τ b.val c.val := by
  have h : (∑ c, (data s x).assign c *
      (if wire b.val = image ((colors x).relabel τ) ∘ wire c
        then (d.character ((colors x).relabel τ) : ℂ) else 0)) ≠ 0 := by
    rw [phase_one s x d uniform]
    exact b.property
  obtain ⟨c,_,hc⟩ := Finset.exists_ne_zero_of_sum_ne_zero h
  exact ⟨⟨c,left_ne_zero_of_mul hc⟩,of_not_not fun ne => right_ne_zero_of_mul hc (if_neg ne)⟩

include uniform in
theorem Linked.amplitude {τ : (colors x).Names} {b c : g.Pending q 0}
    (h : Linked x τ b c) :
    assignment s x b = assignment s x c * (d.character ((colors x).relabel τ) : ℂ) := by
  have eq := phase_one s x d uniform b τ
  erw [Fintype.sum_eq_single c] at eq
  · erw [if_pos h] at eq
    exact eq.symm
  · intro a ne
    erw [if_neg (fun e => ne (Linked.unique x e h)),mul_zero]

include uniform in
def permute (τ : (colors x).Names) : Live s x ≃ Live s x := by
  let f := fun b => (linked_exists s x d uniform τ b).choose
  refine Equiv.ofBijective f (Finite.injective_iff_bijective.mp ?_)
  intro b c e
  have hb : Linked x τ b.val (f b).val := (linked_exists s x d uniform τ b).choose_spec
  rw [e] at hb
  exact Subtype.ext (wire_injective _ _
    (hb.trans (linked_exists s x d uniform τ c).choose_spec.symm))

include uniform in
theorem permute_link (τ : (colors x).Names) (b : Live s x) :
    Linked x τ b.val (permute s x d uniform τ b).val :=
  (linked_exists s x d uniform τ b).choose_spec

private theorem sort_unique (f : Fin n → ℕ) (inj : Function.Injective f) :
    ∃! p : GroupN n, StrictMono (f ∘ p) := by
  let U := Finset.univ.image f
  have sz : U.card = n := by rw [show U = Finset.univ.image f from rfl,
    Finset.card_image_of_injective _ inj,Finset.card_univ,Fintype.card_fin]
  have mem (i : Fin n) : ∃ t, f t = U.orderEmbOfFin sz i := by
    obtain ⟨t,_,e⟩ := Finset.mem_image.mp (U.orderEmbOfFin_mem sz i)
    exact ⟨t,e⟩
  choose p e using mem
  have hp : Function.Injective p := fun u v he => (U.orderEmbOfFin sz).injective
    ((e u).symm.trans ((congrArg _ he).trans (e v)))
  let P := Equiv.ofBijective p (Finite.injective_iff_bijective.mp hp)
  have inc : StrictMono (f ∘ P) := by
    rw [show f ∘ P = U.orderEmbOfFin sz from funext e]
    exact (U.orderEmbOfFin sz).strictMono
  refine ⟨P,inc,?_⟩
  intro q hq
  have eq : f ∘ q = f ∘ P :=
    (hq.range_inj inc).mp ((q.surjective.range_comp _).trans (P.surjective.range_comp _).symm)
  exact Equiv.ext fun j => inj (congrFun eq j)

include uniform in
theorem ordered_unique (b : Live s x) :
    ∃! τ : (colors x).Names, Ordered x (permute s x d uniform τ b).val := by
  have hh (i : Fin q) := sort_unique _ (pos_injective x b.val i)
  let p : (colors x).Names := fun i => (hh i).choose
  refine ⟨p,?_,?_⟩
  · intro i
    rw [Linked.move x (permute_link s x d uniform p b)]
    exact (hh i).choose_spec.1
  · intro τ e
    funext i
    have h := e i
    rw [Linked.move x (permute_link s x d uniform τ b)] at h
    exact (hh i).choose_spec.2 _ h

include uniform in
/-- Sorting old preimages is a bijection, with precisely one extra
permutation of the unmatched names per column. -/
def removeNames : Live s x ≃ Sorted s x × (colors x).Names := by
  let f := fun z : Sorted s x × (colors x).Names => (permute s x d uniform z.2).symm z.1.val
  refine (Equiv.ofBijective f ⟨?_,?_⟩).symm
  · rintro ⟨a,p⟩ ⟨b,t⟩ e
    change (permute s x d uniform p).symm a.val = (permute s x d uniform t).symm b.val at e
    have et : p = t := (ordered_unique s x d uniform ((permute s x d uniform p).symm a.val)).unique
      (by rw [Equiv.apply_symm_apply];exact a.property)
      (by rw [e,Equiv.apply_symm_apply];exact b.property)
    subst t
    exact Prod.ext (Subtype.ext ((permute s x d uniform p).symm.injective e)) rfl
  · intro b
    obtain ⟨τ,h,_⟩ := ordered_unique s x d uniform b
    exact ⟨(⟨permute s x d uniform τ b,h⟩,τ),Equiv.symm_apply_apply _ _⟩

include uniform in
theorem removeNames_link (z : Sorted s x × (colors x).Names) :
    Linked x z.2 ((removeNames s x d uniform).symm z).val z.1.val := by
  have h := permute_link s x d uniform z.2 ((permute s x d uniform z.2).symm z.1.val)
  rw [Equiv.apply_symm_apply] at h
  exact h

end Fourier.RectangleSchedule.Geometry.Inbound
