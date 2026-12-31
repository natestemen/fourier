import Fourier.StaircaseCauchyToggle

/-!
# Exact in-place parallel involutions from one shared loader

A single pair of forward and reversed inequality, comparison or gather
programs implements all lane permutations. The operator statement is
on the full lane alphabet, including arbitrary dirty input words.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean CliffordT.Reversible Fmm.Rect Exterior Exterior.Batch
open Fmm.Square.Pulse (atLabel isometry)

variable {m n k b c q : ℕ} {T : Type}
    (E : LaneMap T n m k) (u : Fin b ↪ Fin n)
    (L : Loader m c k b) (space : m+c+k*b ≤ q)

def inplace := L.word ++ lower (xs E u c) ++ reverse L.word
def applyMask := place (Source.wires space) (inplace E u L)

theorem mask_price : (applyMask E u L space).length = 2*L.word.length + k*b := by
  rw [applyMask,place_length,inplace,List.length_append,List.length_append,xs_cost,
    reverse_length]
  omega

theorem mask_twice (x : Bits n) (y : Bits b) : mask u (mask u x y) y = x := by
  funext j
  by_cases h : ∃ i, u i = j
  · obtain ⟨i,rfl⟩ := h
    simp [mask]
  · rw [mask,fill_outside _ _ _ _ h,mask,fill_outside _ _ _ _ h]

variable (f : Bits n → Bits b)
    (spec : ∀ t z i, L.answer (E.encode (t,z)) i = f (z i))
    (stable : ∀ x, f (mask u x (f x)) = f x)

def mutate (x : Bits n) := mask u x (f x)

include stable in
theorem mutate_inv : Function.Involutive (mutate u f) := by
  intro x
  rw [mutate,mutate,stable,mask_twice]

include stable in
theorem mutate_iso :
    (atLabel (mutate u f))ᴴ * atLabel (mutate u f) = 1 :=
  isometry _ (mutate_inv u f stable).injective

include spec stable in
theorem inplace_basis (t : T) (z : Fin k → Bits n) :
    eval (inplace E u L) (ket (Loader.initial E.encode c b (t,z))) =
      ket (Loader.initial E.encode c b (t,mutate u f ∘ z)) := by
  have diff := xs_apply (c := c) E u t z (f ∘ z)
  have sf (z : Fin k → Bits n) : L.answer (E.encode (t,z)) = f ∘ z := funext (spec t z)
  have sf' : f ∘ (mutate u f ∘ z) = f ∘ z := funext fun i => stable (z i)
  have mid : execute (xs E u c) (L.loaded E.encode (t,z)) =
      L.loaded E.encode (t,mutate u f ∘ z) := by
    change execute _ (Boolean.Bank.state c _ (L.answer (E.encode (t,z)))) =
      Boolean.Bank.state c _ (L.answer (E.encode (t,mutate u f ∘ z)))
    rw [sf,sf,sf']
    exact diff
  rw [inplace,eval_append,eval_append,ket,L.action,eval_lower_basis,mid,
    ← L.action,eval_reverse,LinearIsometryEquiv.symm_apply_apply]

private theorem padded (fit : m ≤ q) (x : Bits m) :
    Source.pad space (Boolean.layout c x (fun _ : Fin (k*b) => false)) = Source.pad fit x := by
  funext i
  by_cases h : i.val < m+c+k*b
  · simp [Source.pad,Boolean.layout,h]
  · simp [Source.pad,h,show ¬i.val < m by omega]

include spec stable in
theorem mask_basis (fit : m ≤ q) (t : T) (z : Fin k → Bits n) :
    eval (applyMask E u L space) (ket (Source.pad fit (E.encode (t,z)))) =
      ket (Source.pad fit (E.encode (t,mutate u f ∘ z))) := by
  have pad (z : Fin k → Bits n) :
      Source.pad fit (E.encode (t,z)) =
        Source.pad space (Loader.initial E.encode c b (t,z)) := (padded space fit _).symm
  rw [pad,pad,applyMask,ket,ket,← Source.embed_basis,← Source.embed_basis,Source.run]
  exact congrArg _ (inplace_basis E u L f spec stable t z)

variable [Fintype T]

theorem permutation_runs (fit : m ≤ q) (G : Circuit q) (p : Bits n → Bits n)
    (rule : ∀ t z, eval G (ket (Source.pad fit (E.encode (t,z)))) =
      ket (Source.pad fit (E.encode (t,p ∘ z)))) :
    Runs (Particle.common E fit) (Particle.common E fit) G (atLabel p) 0 := by
  intro z
  rw [zero_mul,dist_le_zero]
  apply from_columns
  intro t x
  simp only [Particle.tensor_at,ite_smul,zero_smul,one_smul,Finset.sum_ite_eq',
    Finset.mem_univ,if_true]
  exact rule t x

include spec stable in
theorem mask_runs (fit : m ≤ q) :
    Runs (Particle.common E fit) (Particle.common E fit)
      (applyMask E u L space) (atLabel (mutate u f)) 0 :=
  permutation_runs E fit _ _ (mask_basis E u L space f spec stable fit)

end Fourier.Staircase.Cauchy
