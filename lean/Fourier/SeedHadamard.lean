import Fourier.PlacedColumn
import Fourier.CircuitCode
import Fourier.SeedWedge

/-!
# Uniform binary seeds on selected wires

All key bits receive a single Hadamard each. Equality is proved in
the ambient Hilbert space, including spectators outside the bank.
-/

noncomputable section
open scoped Classical
namespace Fourier.CliffordT.Hadamard
open Exterior.Seed
variable {n q : ℕ}

def layer (l : List (Fin n)) : Circuit n := l.reverse.map Gate.h

def off (l : List (Fin n)) (x : Bits n) : Prop := ∀ i, i ∉ l → x i = false

theorem step (l : List (Fin n)) (nd : l.Nodup) (x : Bits n) :
    eval (layer l) (EuclideanSpace.basisFun _ ℂ (fun _ => false)) x =
      if off l x then halfRoot^l.length else 0 := by
  induction l generalizing x with
  | nil =>
    have e : off [] x ↔ x = (fun _ => false) := by simp [off,funext_iff]
    simp [layer,e,EuclideanSpace.basisFun_apply,PiLp.single_apply]
  | cons i l ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    have a : off l x ↔ off (i::l) x ∧ x i = false := by
      simp only [off,List.mem_cons,not_or]
      exact ⟨fun h => ⟨fun j e => h j e.2,h i fresh⟩,fun ⟨h,b⟩ j hj =>
        if e : j = i then by rw [e,b] else h j ⟨e,hj⟩⟩
    have b : off l (flip i x) ↔ off (i::l) x ∧ x i = true := by
      simp only [off,List.mem_cons,not_or]
      constructor
      · intro e
        exact ⟨fun j f => by simpa only [flip_other f.1] using e j f.2,
          by simpa using e i fresh⟩
      · rintro ⟨h,b⟩ j hj
        by_cases e : j = i
        · simp [e,b]
        · rw [flip_other e,h _ ⟨e,hj⟩]
    have ch : layer (i::l) = layer l ++ [.h i] := by simp [layer]
    rw [ch,eval_append,eval_cons,eval_nil,Gate.h_apply,ih nd,ih nd,List.length_cons,pow_succ]
    by_cases e : off (i::l) x <;> cases h : x i <;> simp [a,b,e,h,mul_comm]

def spread (f : Fin n ↪ Fin q) : Circuit q :=
  place f (layer (List.finRange n))

theorem length (f : Fin n ↪ Fin q) : (spread f).length = n := by simp [spread,layer]

theorem entry (f : Fin n ↪ Fin q) (x y : Bits q) (blank : ∀ i, x (f i) = false)
    (same : SameOutside f x y) :
    eval (spread f) (EuclideanSpace.basisFun _ ℂ x) y = halfRoot^n := by
  have eq : x ∘ f = (fun _ => false) := funext blank
  rw [spread,eval_place,slice_basis _ same,eq,step _ (List.nodup_finRange _)]
  simp [off]

theorem normalization (k w : ℕ) : halfRoot ^ (k*w) = (weight k (2^w) : ℂ) := by
  let t := Real.sqrt 2 / 2
  have he : t^2 = 2⁻¹ := by
    unfold t
    rw [div_pow,Real.sq_sqrt (by norm_num)]
    norm_num
  have h : t^(k*w) = weight k (2^w) := by
    have a : (t^(k*w))^2 = weight k (2^w)^2 := by
      rw [← pow_mul, Nat.mul_comm (k*w) 2, pow_mul,he,weight,inv_pow,inv_pow,Real.sq_sqrt (by positivity)]
      simp only [Keys,Fintype.card_fun,Fintype.card_fin,Nat.cast_pow,Nat.cast_ofNat]
      rw [← pow_mul,Nat.mul_comm k w]
    exact (sq_eq_sq₀ (by unfold t; positivity) (by unfold weight; positivity)).mp a
  rw [← h,Complex.ofReal_pow]
  simp [t,halfRoot]

variable {ι : Type} [Fintype ι] {k w : ℕ}
    (C : ι ↪ Bits q) (E : (Keys k (2^w) × ι) ↪ Bits q)
    (f : Fin (k*w) ↪ Fin q)
    (blank : ∀ i j, C i (f j) = false)
    (outside : ∀ a i, SameOutside f (C i) (E (a,i)))
    (onto : ∀ i y, SameOutside f (C i) y → ∃ a, y = E (a,i))

include blank outside onto in
theorem load (x : Exterior.Space ι) :
    eval (spread f) (Code.encode C x) = Code.encode E (uniform k (2^w) x) := by
  have ex (y : Bits q) (i : ι) (no : ∀ a, y ≠ E (a,i)) :
      eval (spread f) (EuclideanSpace.basisFun _ ℂ (C i)) y = 0 := by
    have h : ¬SameOutside f (C i) y := fun e => by
      obtain ⟨a,r⟩ := onto i y e
      exact no a r
    unfold SameOutside at h
    push Not at h
    obtain ⟨j,hj,e⟩ := h
    exact column_outside _ _ _ _ _ (by simpa using hj) e
  ext y
  conv_lhs =>
    rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr x]
  simp only [map_sum,map_smul,EuclideanSpace.basisFun_repr,Code.basis,WithLp.ofLp_sum,
    Finset.sum_apply,PiLp.smul_apply,smul_eq_mul]
  by_cases h : y ∈ Set.range E
  · obtain ⟨⟨a,i⟩,rfl⟩ := h
    rw [Code.present,Finset.sum_eq_single i]
    · rw [entry _ _ _ (blank i) (outside a i),normalization,mul_comm]
      rfl
    · intro j _ e
      rw [ex, mul_zero]
      exact fun b eq => e (Prod.mk.inj (E.injective eq)).2.symm
    · simp
  · rw [Code.outside _ _ _ h]
    exact Finset.sum_eq_zero fun i _ => by
      rw [ex _ _ (fun a e => h ⟨(a,i),e.symm⟩),mul_zero]

end Fourier.CliffordT.Hadamard
