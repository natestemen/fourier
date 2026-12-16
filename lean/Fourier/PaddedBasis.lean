import Fourier.Exterior
import Mathlib.Data.Sum.Order
import Mathlib.Data.Matrix.Block
import Mathlib.LinearAlgebra.Matrix.DotProduct

/-!
# A common ordered alphabet for every exterior degree

The first N modes are inert. Use precisely its first N-k modes as
occupied dummy letters, in increasing order, followed by the k actual
letters. The mode alphabet and the single-particle matrix are identical
for every k, including zero.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Padding
variable {α β : Type} [LinearOrder α] [LinearOrder β] {l k N : ℕ}

abbrev Alphabet (N : ℕ) (α : Type) := Fin N ⊕ₗ α

def dummy (i : Fin l) (e : l+k = N) : Alphabet N α :=
  toLex (.inl (Fin.cast e (i.castAdd k)))

def real (N : ℕ) (i : α) : Alphabet N α := toLex (.inr i)

def positions (e : l+k = N) : Fin l ⊕ Fin k ≃ Fin N :=
  finSumFinEquiv.trans (finCongr e)

def letters (e : l+k = N) (P : Basis α k) : Fin N → Alphabet N α :=
  Sum.elim (fun i => dummy i e) (real N ∘ word P) ∘ (positions e).symm

theorem front (e : l+k = N) (P : Basis α k) (i : Fin l) :
    letters e P (positions e (.inl i)) = dummy i e := by simp [letters]

theorem back (e : l+k = N) (P : Basis α k) (i : Fin k) :
    letters e P (positions e (.inr i)) = real N (word P i) := by simp [letters]

theorem sorted (e : l+k = N) (P : Basis α k) : StrictMono (letters e P) := by
  intro i j
  obtain ⟨a|a,rfl⟩ := (positions e).surjective i <;>
    obtain ⟨b|b,rfl⟩ := (positions e).surjective j <;> intro t
  · rw [front,front]
    exact Sum.Lex.inl_lt_inl_iff.mpr t
  · rw [front,back]
    exact Sum.Lex.inl_lt_inr _ _
  · change l + a.val < b.val at t
    omega
  · rw [back,back]
    change l + a.val < l + b.val at t
    exact Sum.Lex.inr_lt_inr_iff.mpr ((P.val.orderEmbOfFin P.property).strictMono
      (Fin.lt_def.mpr (by omega)))

def fill (e : l+k = N) (P : Basis α k) : Basis (Alphabet N α) N :=
  ⟨Finset.univ.image (letters e P), by
    rw [Finset.card_image_of_injective _ (sorted e P).injective]
    simp⟩

theorem filled (e : l+k = N) (P : Basis α k) : word (fill e P) = letters e P :=
  (Finset.orderEmbOfFin_unique (fill e P).property
    (fun i => Finset.mem_image_of_mem _ (Finset.mem_univ i)) (sorted e P)).symm

def insert (e : l+k = N) : Basis α k ↪ Basis (Alphabet N α) N where
  toFun := fill e
  inj' P Q eq := by
    have h := congrArg word eq
    rw [filled,filled] at h
    exact ((reorder_eq_iff P Q 1 1).mp (funext fun i => by
      have t := congrFun h (positions e (.inr i))
      rw [back,back] at t
      exact Sum.inr.inj (toLex.injective t))).1

end Fourier.Exterior.Padding
