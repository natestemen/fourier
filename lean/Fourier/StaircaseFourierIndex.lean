import Fourier.StaircaseFourierAssembly

/-!
# A coherent extraction at a public width

The actual group size, memory alphabet, and carrier all depend on a
retained label. Each stage is an isometry on the full input space.
The action is applied before the forward Fourier subcall, and the
exact inverse sequence is used on the changed tableau index.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}

structure Family (ι : Type) (u : ℕ) where
  size : ι → ℕ
  fits : ∀ i, size i ≤ u
  X : ι → Type
  W : ι → Type
  finiteX : ∀ i, Fintype (X i)
  finiteW : ∀ i, Fintype (W i)
  action : ∀ i, Action (size i) (X i)
  law : ∀ i, Law (action i)
  unit : ∀ i, UnitaryAction (action i)
  swap : ∀ i, Reindex (size i) (W i)

attribute [instance] Family.finiteX Family.finiteW

namespace Family
variable (F : Family ι u)

abbrev Raw := Σ i : ι, F.W i × F.X i
abbrev Extended (Z : ι → Type) := Σ i : ι, F.W i × F.X i × Z i
abbrev Groups := F.Extended (fun i => GroupN (F.size i))
abbrev Labels := F.Extended (fun i => Label (F.size i))

abbrev Base := ∀ i, F.W i → F.X i → ℂ
abbrev Layer (Z : ι → Type) := ∀ i, F.W i → F.X i → Z i → ℂ
abbrev Space (A : Type) [Fintype A] := EuclideanSpace ℂ A

structure Wave (m : ℕ) where
  coeff : Logical m → F.Base
  inner_eq : ∀ x y, (∑ i, pairIP (coeff x i) (coeff y i)) = inner ℂ x y

namespace Wave
variable {F} (V : F.Wave m)

def changed : F.Wave m where
  coeff x i := Carrier.Circuit.shift (F.action i) (F.swap i) (V.coeff x i)
  inner_eq x y := by simp only [shift_ip (F.law _) (F.unit _),V.inner_eq]

def base : Logical m →ₗᵢ[ℂ] Space F.Raw :=
  Chunks.fromInner (fun v => WithLp.toLp 2 (fun i => V.coeff v i.1 i.2.1 i.2.2)) (by
    intro x y
    rw [PiLp.inner_apply,Fintype.sum_sigma,← V.inner_eq]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [Fintype.sum_prod_type]
    simp only [pairIP,ip,RCLike.inner_apply,mul_comm])

def layer {Z : ι → Type} [∀ i, Fintype (Z i)] (v : Logical m → F.Layer Z)
    (ip : ∀ x y, (∑ i, tripleIP (v x i) (v y i)) = inner ℂ x y) :
    Logical m →ₗᵢ[ℂ] Space (F.Extended Z) :=
  Chunks.fromInner (fun x => WithLp.toLp 2 (fun j => v x j.1 j.2.1 j.2.2.1 j.2.2.2)) (by
    intro x y
    rw [PiLp.inner_apply,Fintype.sum_sigma,← ip]
    refine Finset.sum_congr rfl fun i _ => ?_
    simp only [Fintype.sum_prod_type,tripleIP,pairIP,Carrier.Circuit.ip,RCLike.inner_apply,mul_comm])

def prepared : Logical m →ₗᵢ[ℂ] Space F.Groups :=
  layer (F := F) (Z := fun i => GroupN (F.size i))
    (fun x i => uniform (F.size i) (V.coeff x i)) (by
      intro x y
      simp only [uniform_ip,V.inner_eq])

def controlled (x : Logical m) (i : ι) (a : F.W i) (z : F.X i) (g : GroupN (F.size i)) :=
  F.action i g (fun j => uniform (F.size i) (V.coeff x i) a j g) z

def acted : Logical m →ₗᵢ[ℂ] Space F.Groups :=
  layer (F := F) (Z := fun i => GroupN (F.size i)) V.controlled (by
    intro x y
    rw [← V.inner_eq]
    refine Finset.sum_congr rfl fun i _ => ?_
    rw [← uniform_ip (F.size i)]
    refine Finset.sum_congr rfl fun a _ => ?_
    unfold pairIP ip
    rw [Finset.sum_comm,Finset.sum_comm (s := Finset.univ (α := F.X i))]
    exact Finset.sum_congr rfl fun g _ => F.unit i g _ _)

def exposed : Logical m →ₗᵢ[ℂ] Space F.Labels :=
  layer (F := F) (Z := fun i => Label (F.size i))
    (fun x i => expose (F.action i) (uniform (F.size i) (V.coeff x i))) (by
      intro x y
      simp only [expose_ip (F.unit _),uniform_ip,V.inner_eq])

theorem fourier_at (x : Logical m) (i : ι) (a : F.W i) (z : F.X i) (l : Label (F.size i)) :
    V.exposed x ⟨i,a,z,l⟩ = fourier (F.size i) (fun g => V.acted x ⟨i,a,z,g⟩) l := rfl

end Wave
end Family
end Fourier.Staircase.Transform.Index
