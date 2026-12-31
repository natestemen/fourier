import Fourier.StaircaseProfilePaint

/-!
# Compiling a layout with fixed ancillas

A field may be surrounded by any fixed bits. The literal preparation
or remapping word pays for its field and the nonzero ancillas only.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Wire
open CliffordT CliffordT.Reversible

structure Field (n q : ℕ) where
  code : Bits n → Bits q
  loc : Fin n ↪ Fin q
  atLoc : ∀ x i, code x (loc i) = x i
  elsewhere : ∀ x a, a ∉ Set.range loc → code x a = code (blank _) a

namespace Field
variable {n q r Q : ℕ} (F : Field n q)

def identity (n : ℕ) : Field n n where
  code x := x
  loc := Function.Embedding.refl _
  atLoc _ _ := rfl
  elsewhere _ a miss := (miss ⟨a,rfl⟩).elim

def pre (u : Bits r) : Field n (r+q) where
  code x := Fin.append u (F.code x)
  loc := F.loc.trans ⟨Fin.natAdd r,Fin.natAdd_injective _ _⟩
  atLoc x i := by rw [Function.Embedding.trans_apply];exact (Fin.append_right _ _ _).trans (F.atLoc x i)
  elsewhere x a miss := by
    cases a using Fin.addCases with
    | left a => simp
    | right a =>
      rw [Fin.append_right,Fin.append_right]
      apply F.elsewhere
      rintro ⟨i,rfl⟩
      exact miss ⟨i,rfl⟩

def post (u : Bits r) : Field n (q+r) where
  code x := Fin.append (F.code x) u
  loc := F.loc.trans ⟨Fin.castAdd r,Fin.castAdd_injective _ _⟩
  atLoc x i := by rw [Function.Embedding.trans_apply];exact (Fin.append_left _ _ _).trans (F.atLoc x i)
  elsewhere x a miss := by
    cases a using Fin.addCases with
    | right a => simp
    | left a =>
      rw [Fin.append_left,Fin.append_left]
      apply F.elsewhere
      rintro ⟨i,rfl⟩
      exact miss ⟨i,rfl⟩

def cost := ones (F.code (blank _))

@[simp] theorem cost_id (n : ℕ) : (identity n).cost = 0 := ones_blank _
@[simp] theorem cost_post (u : Bits r) : (F.post u).cost = F.cost + ones u :=
  ones_append _ _
@[simp] theorem cost_pre (u : Bits r) : (F.pre u).cost = ones u + F.cost :=
  ones_append _ _

def clear := paint (F.code (blank _))

theorem cleared (x : Bits n) (i : Fin n) :
    execute F.clear (F.code x) (F.loc i) = x i := by
  rw [clear,paint_at,F.atLoc,F.atLoc]
  exact Bool.xor_false _

theorem freed (x : Bits n) (i : Fin q) (miss : i ∉ Set.range F.loc) :
    execute F.clear (F.code x) i = false := by
  rw [clear,paint_at,F.elsewhere x i miss,Bool.xor_self]

variable (G : Field n q)

theorem compile :
    ∃ C : Circuit q, C.length ≤ F.cost + 3*n + G.cost ∧
      ∀ x, eval C (ket (F.code x)) = ket (G.code x) := by
  obtain ⟨gs,π,le,word,loc⟩ := move F.loc G.loc
  refine ⟨lower (F.clear ++ gs ++ G.clear.reverse),?_,?_⟩
  · rw [← bill_eq_length,bill_append,bill_append,bill_reverse,clear,clear,paint_price,paint_price]
    exact Nat.add_le_add_right (Nat.add_le_add_left le _) _
  intro x
  have h : execute gs (execute F.clear (F.code x)) = execute G.clear (G.code x) := by
    rw [word]
    funext i
    by_cases hit : i ∈ Set.range G.loc
    · obtain ⟨i,rfl⟩ := hit
      rw [Function.comp_apply,loc,F.cleared,G.cleared]
    rw [Function.comp_apply,G.freed x _ hit]
    apply F.freed
    rintro ⟨i,e⟩
    exact hit ⟨i,π.injective ((loc i).trans e)⟩
  rw [ket,eval_lower_basis,execute_append,execute_append,h,execute_reverse]

def word := (F.compile G).choose

theorem length : (F.word G).length ≤ F.cost + 3*n + G.cost := (F.compile G).choose_spec.1

theorem acts (x : Bits n) : eval (F.word G) (ket (F.code x)) = ket (G.code x) :=
  (F.compile G).choose_spec.2 x

end Field
end Fourier.Staircase.Profile.Wire
