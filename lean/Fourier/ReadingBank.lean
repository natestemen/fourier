import Fourier.ReadingPair

/-!
# One saved register for each chunk

A bank holds all the shape-index pairs. Access to one pair is by the
complete extraction circuit on that factor, with the others untouched.
Reverse access across an intertwiner clears every memory location.
-/

noncomputable section
open scoped Classical
namespace Fourier.Contents.Reading.Bank
open Young Strip Layout Carrier.Circuit
variable {I X Y : Type} {k : I → ℕ}

abbrev MemoryFile (k : I → ℕ) := ∀ i, Memory (k i)
abbrev Family (k : I → ℕ) (X : Type) := ∀ i, Action (k i) X

def blank (k : I → ℕ) : MemoryFile k := fun _ => none

def access (b : ℕ) (D : Family k X) (i : I) :
    (MemoryFile k → X → ℂ) →ₗ[ℂ] MemoryFile k → X → ℂ where
  toFun z m := Carrier.Circuit.shift (D i) (Carrier.save (fun A => index A b))
    (fun a => z (Function.update m i a)) (m i)
  map_add' u v := by
    funext m
    exact congrFun (map_add (Carrier.Circuit.shift (D i) (Carrier.save (fun A => index A b)))
      (fun a => u (Function.update m i a)) (fun a => v (Function.update m i a))) (m i)
  map_smul' c u := by
    funext m
    exact congrFun (map_smul (Carrier.Circuit.shift (D i) (Carrier.save (fun A => index A b)))
      c (fun a => u (Function.update m i a))) (m i)

def store (b : ℕ) (D : Family k X) : List I → (X → ℂ) →ₗ[ℂ] MemoryFile k → X → ℂ
  | [] => insert (blank k)
  | i::is => (access b D i).comp (store b D is)

def clear (b : ℕ) (D : Family k X) :
    List I → (MemoryFile k → X → ℂ) →ₗ[ℂ] MemoryFile k → X → ℂ
  | [] => LinearMap.id
  | i::is => (clear b D is).comp (access b D i)

variable (b : ℕ) {D : Family k X} {E : Family k Y} {L : (X → ℂ) →ₗ[ℂ] Y → ℂ}

theorem slice_access (D : Family k X) (i : I) (z : MemoryFile k → X → ℂ) (m : MemoryFile k) :
    (fun a => access b D i z (Function.update m i a)) =
      Carrier.Circuit.shift (D i) (Carrier.save (fun A => index A b))
        (fun a => z (Function.update m i a)) := by
  funext a
  simp only [access,LinearMap.coe_mk,AddHom.coe_mk,Function.update_self,Function.update_idem]

theorem access_twice (i : I) (law : Law (D i)) (z : MemoryFile k → X → ℂ) :
    access b D i (access b D i z) = z := by
  funext m
  let π : Reindex (k i) (Memory (k i)) := Carrier.save (fun A => index A b)
  change Carrier.Circuit.shift (D i) π
    (fun a => access b D i z (Function.update m i a)) (m i) = _
  rw [slice_access]
  have h := congrFun (undo (D i) π law (fun a => z (Function.update m i a))) (m i)
  rw [Function.update_eq_self] at h
  exact h

theorem access_across (i : I) (law : Law (D i)) (h : Across (D i) (E i) L)
    (z : MemoryFile k → X → ℂ) :
    access b E i (parallel _ L z) = parallel _ L (access b D i z) := by
  funext m
  exact congrFun (h.shift_eq law (Carrier.save (fun A => index A b))
    (fun a => z (Function.update m i a))) (m i)

theorem store_across (law : ∀ i, Law (D i)) (h : ∀ i, Across (D i) (E i) L)
    (ids : List I) (v : X → ℂ) :
    store b E ids (L v) = parallel _ L (store b D ids v) := by
  induction ids with
  | nil => exact (parallel_put L (blank k) v).symm
  | cons i ids ih =>
    rw [store,store,LinearMap.comp_apply,LinearMap.comp_apply,ih,access_across b i (law i) (h i)]

theorem store_clear (law : ∀ i, Law (D i)) (ids : List I) (v : X → ℂ) :
    clear b D ids (store b D ids v) = put (blank k) v := by
  induction ids with
  | nil => rfl
  | cons i ids ih =>
    rw [store,clear,LinearMap.comp_apply,LinearMap.comp_apply,access_twice b i (law i),ih]

theorem clean (law : ∀ i, Law (D i)) (law' : ∀ i, Law (E i))
    (h : ∀ i, Across (D i) (E i) L) (ids : List I) (v : X → ℂ) :
    clear b E ids (parallel _ L (store b D ids v)) = put (blank k) (L v) := by
  rw [← store_across b law h,store_clear b law']

theorem untouched (D : Family k X) (ids : List I) (v : X → ℂ)
    (i : I) (fresh : i ∉ ids) (m : MemoryFile k) (nonempty : m i ≠ none) :
    store b D ids v m = 0 := by
  induction ids generalizing m with
  | nil =>
    have h : m ≠ blank k := fun e => nonempty (congrFun e i)
    exact if_neg h
  | cons j ids ih =>
    simp only [List.mem_cons,not_or] at fresh
    have e : (fun a => store b D ids v (Function.update m j a)) = 0 := by
      funext a
      apply ih fresh.2
      rw [Function.update_of_ne fresh.1]
      exact nonempty
    change Carrier.Circuit.shift (D j) (Carrier.save (fun A => index A b))
      (fun a => store b D ids v (Function.update m j a)) (m j) = _
    rw [e,map_zero]; rfl

theorem store_cons (D : Family k X) (i : I) (ids : List I) (fresh : i ∉ ids)
    (v : X → ℂ) (m : MemoryFile k) :
    store b D (i::ids) v m =
      saved (D i) (fun A => index A b) (store b D ids v (Function.update m i none)) (m i) := by
  have e : (fun a => store b D ids v (Function.update m i a)) =
      put none (store b D ids v (Function.update m i none)) := by
    funext a
    by_cases ha : a = none
    · subst a; rw [put,if_pos rfl]
    rw [put,if_neg ha]
    apply untouched b _ _ _ i fresh
    rwa [Function.update_self]
  change Carrier.Circuit.shift (D i) (Carrier.save (fun A => index A b))
    (fun a => store b D ids v (Function.update m i a)) (m i) = _
  rw [e]; rfl

end Fourier.Contents.Reading.Bank
