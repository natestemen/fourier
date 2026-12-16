import Fourier.FmmPacket
import Fourier.FmmGate

/-!
# Sparse binary prefix trees with input-dependent weights

Weights may depend on all spectators but are fixed while writing the
target register. Absence of a whole block is represented by the all-zero
word and a separate miss bit. No new leaves are assigned positive weight
to eliminate zero denominators.
-/

noncomputable section
namespace Fourier.Fmm
open Finset Real CliffordT

structure Tree (n m : ℕ) (Z : Type*) where
  wire : Fin m ↪ Fin n
  label : Z ↪ Bits m
  weight : Bits n → Z → ℝ
  nonneg : ∀ x z, 0 ≤ weight x z
  independent : ∀ x i b, weight (Function.update x (wire i) b) = weight x

namespace Tree
variable {n m : ℕ} {Z : Type*} [Fintype Z] (T : Tree n m Z)

def agrees (r : ℕ) (x : Bits n) (z : Z) :=
  ∀ j : Fin m, r ≤ j.val → T.label z j = x (T.wire j)

instance (r : ℕ) (x : Bits n) (z : Z) : Decidable (T.agrees r x z) := by
  unfold agrees; infer_instance

def node (r : ℕ) (x : Bits n) := univ.filter (T.agrees r x)
def child (i : Fin m) (x : Bits n) (b : Bool) :=
  T.node i.val (Function.update x (T.wire i) b)

def mass (r : ℕ) (x : Bits n) := ∑ z ∈ T.node r x, T.weight x z ^ 2
def part (i : Fin m) (x : Bits n) (b : Bool) := ∑ z ∈ T.child i x b, T.weight x z ^ 2

theorem mass_nonneg (r : ℕ) (x : Bits n) : 0 ≤ T.mass r x := sum_nonneg fun _ _ => sq_nonneg _
theorem part_nonneg (i : Fin m) (x : Bits n) (b : Bool) :
    0 ≤ T.part i x b := sum_nonneg fun _ _ => sq_nonneg _

theorem root (x : Bits n) : T.mass m x = Packet.mass (T.weight x) := by
  have e : T.node m x = univ := by
    ext z
    simp [node,agrees,show ∀ j : Fin m, ¬m ≤ j.val from fun j => j.isLt.not_ge]
  rw [mass,e,Packet.mass]

theorem leaf (x : Bits n) (z : Z) (h : x ∘ T.wire = T.label z) :
    T.mass 0 x = T.weight x z ^ 2 := by
  rw [mass,node,sum_filter,sum_eq_single z]
  · rw [if_pos]
    exact fun j _ => (congrFun h j).symm
  · intro u _ ne
    exact if_neg fun e => ne (T.label.injective ((funext fun j => e j (Nat.zero_le _)).trans h))
  · simp

theorem absent (x : Bits n) (h : ∀ z, x ∘ T.wire ≠ T.label z) : T.mass 0 x = 0 := by
  rw [mass,node,sum_filter]
  apply sum_eq_zero
  intro z _
  exact if_neg fun e => h z (funext fun j => (e j (Nat.zero_le _)).symm)

theorem mem_child (i : Fin m) (x : Bits n) (b : Bool) (z : Z) :
    z ∈ T.child i x b ↔ z ∈ T.node (i.val+1) x ∧ T.label z i = b := by
  simp only [child,node,mem_filter,mem_univ,true_and,agrees]
  constructor
  · intro h
    refine ⟨fun j hj => ?_, by simpa using h i le_rfl⟩
    rw [h j (by omega), Function.update_of_ne (T.wire.injective.ne (by omega))]
  · rintro ⟨h,e⟩ j hj
    by_cases f : j = i
    · subst j; simp [e]
    · rw [h j (by omega),Function.update_of_ne (T.wire.injective.ne f)]

theorem children (i : Fin m) (x : Bits n) :
    T.part i x false + T.part i x true = T.mass (i.val+1) x := by
  classical
  unfold part mass
  have dis : Disjoint (T.child i x false) (T.child i x true) := by
    rw [Finset.disjoint_left]
    intro z h g
    have := ((T.mem_child _ _ _ _).mp h).2
    have := ((T.mem_child _ _ _ _).mp g).2
    grind
  have e : T.child i x false ∪ T.child i x true = T.node (i.val+1) x := by
    ext z
    rw [mem_union,mem_child,mem_child]
    cases T.label z i <;> simp
  rw [←sum_union dis,e]

theorem part_self (i : Fin m) (x : Bits n) : T.part i x (x (T.wire i)) = T.mass i.val x := by
  rw [part,child,Function.update_eq_self,mass]

theorem part_update (i : Fin m) (x : Bits n) (v b : Bool) :
    T.part i (Function.update x (T.wire i) v) b = T.part i x b := by
  simp only [part,child,T.independent,Function.update_idem]

omit [Fintype Z] in
theorem flip_as_update (i : Fin m) (x : Bits n) :
    flip (T.wire i) x = Function.update x (T.wire i) (!(x (T.wire i))) := by
  funext j
  by_cases e : j = T.wire i
  · subst j; rw [flip_self,Function.update_self]
  · rw [flip_other e,Function.update_of_ne e]

theorem parent_flip (i : Fin m) (x : Bits n) :
    T.mass (i.val+1) (flip (T.wire i) x) = T.mass (i.val+1) x := by
  rw [←children,flip_as_update,part_update,part_update,children]

theorem root_flip (i : Fin m) (x : Bits n) :
    T.mass m (flip (T.wire i) x) = T.mass m x := by
  rw [root,flip_as_update,independent,root]

theorem mass_le_root (r : ℕ) (x : Bits n) : T.mass r x ≤ T.mass m x := by
  rw [root,Packet.mass]
  exact sum_le_sum_of_subset_of_nonneg (subset_univ _) fun _ _ _ => sq_nonneg _

/-- The two real child masses define a positive-angle rotation.
Both zero is deliberately encoded as identity. -/
def turn (l r : ℝ) := if l+r = 0 then 0 else arccos (√(l/(l+r)))

theorem turn_spec {l r : ℝ} (hl : 0 ≤ l) (hr : 0 ≤ r) (hp : 0 < l+r) :
    cos (turn l r) = √(l/(l+r)) ∧ sin (turn l r) = √(r/(l+r)) := by
  rw [turn,if_neg hp.ne',cos_arccos (by have := Real.sqrt_nonneg (l/(l+r)); linarith)
    (Real.sqrt_le_one.mpr ((div_le_one hp).mpr (by linarith))),sin_arccos,
    Real.sq_sqrt (by positivity),show 1-l/(l+r) = r/(l+r) by field_simp; ring]
  exact ⟨rfl,rfl⟩

theorem turn_counts {l r : ℝ} (hl : 0 ≤ l) (hr : 0 ≤ r) :
    cos (turn l r) * √(l+r) = √l ∧ sin (turn l r) * √(l+r) = √r := by
  rcases (add_nonneg hl hr).eq_or_lt with h|h
  · have el : l = 0 := by linarith
    have er : r = 0 := by linarith
    simp [el,er]
  · rw [(turn_spec hl hr h).1,(turn_spec hl hr h).2,Real.sqrt_div hl,Real.sqrt_div hr,
      div_mul_cancel₀ _ (sqrt_pos.mpr h).ne',div_mul_cancel₀ _ (sqrt_pos.mpr h).ne']
    exact ⟨rfl,rfl⟩

def theta (i : Fin m) (x : Bits n) := turn (T.part i x false) (T.part i x true)

theorem theta_update (i : Fin m) (x : Bits n) (v : Bool) :
    T.theta i (Function.update x (T.wire i) v) = T.theta i x := by
  rw [theta,part_update,part_update,theta]

theorem theta_empty (i : Fin m) (x : Bits n) (h : T.mass m x = 0) :
    T.theta i x = 0 := by
  have e := T.mass_le_root (i.val+1) x
  rw [theta,turn,children,if_pos (by linarith [T.mass_nonneg (i.val+1) x])]

theorem step (i : Fin m) (x : Bits n) :
    (if x (T.wire i) then sin (T.theta i x) else cos (T.theta i x)) *
      √(T.mass (i.val+1) x) = √(T.mass i.val x) := by
  have e := turn_counts (T.part_nonneg i x false) (T.part_nonneg i x true)
  rw [←T.children i x,←T.part_self i x,theta]
  cases x (T.wire i)
  · exact e.1
  · exact e.2

end Tree
end Fourier.Fmm
