import Fourier.Restriction

/-!
# The cycle transversal

The tag i is the image of the new last letter. The permutation fixes
the letters before i and shifts the remaining old letters up one position.
This is the zero-based version of the transversal used in the paper.
-/

noncomputable section
namespace Fourier.Young
open Equiv

variable {n : ℕ}

private def push (i : Fin (n+1)) : Fin (n+1) → Fin (n+1) :=
  Fin.lastCases i fun a => if a.val < i.val then a.castSucc else a.succ

private theorem push_injective (i : Fin (n+1)) : Function.Injective (push i) := by
  intro a b h
  cases a using Fin.lastCases <;> cases b using Fin.lastCases <;>
    simp only [push, Fin.lastCases_last, Fin.lastCases_castSucc] at h
  · rfl
  all_goals split_ifs at h
  all_goals
    have h' := congrArg Fin.val h
    simp only [Fin.val_castSucc, Fin.val_succ] at h'
    apply Fin.ext
    simp only [Fin.val_last, Fin.val_castSucc]
    omega

def cycle (i : Fin (n+1)) : GroupN (n+1) :=
  Equiv.ofBijective (push i) (Finite.injective_iff_bijective.mp (push_injective i))

theorem cycle_last (i : Fin (n+1)) : cycle i (Fin.last n) = i := by
  change push i (Fin.last n) = _
  simp [push]

theorem cycle_cast (i : Fin (n+1)) (a : Fin n) :
    cycle i a.castSucc = if a.val < i.val then a.castSucc else a.succ := by
  change push i a.castSucc = _
  simp [push]

/-- Enumerate the group exactly once by the tag and smaller permutation. -/
def cosets (n : ℕ) : Fin (n+1) × GroupN n ≃ GroupN (n+1) := by
  refine Equiv.ofBijective (fun a => cycle a.1 * fixLast a.2)
    ((Fintype.bijective_iff_injective_and_card _).mpr ⟨?_, ?_⟩)
  · rintro ⟨i,g⟩ ⟨j,h⟩ he
    change cycle i * fixLast g = cycle j * fixLast h at he
    have ht := congrArg (fun p : GroupN (n+1) => p (Fin.last n)) he
    simp only [Perm.mul_apply, fixLast_last, cycle_last] at ht
    subst j
    rw [fixLast_injective (mul_left_cancel he)]
  · simp [GroupN, Fintype.card_perm, Nat.factorial_succ]

theorem cosets_apply (i : Fin (n+1)) (g : GroupN n) :
    cosets n (i,g) = cycle i * fixLast g := rfl

theorem cosets_tag (g : GroupN (n+1)) : ((cosets n).symm g).1 = g (Fin.last n) := by
  obtain ⟨⟨i,p⟩, rfl⟩ := (cosets n).surjective g
  rw [symm_apply_apply, cosets_apply, Perm.mul_apply, fixLast_last, cycle_last]

end Fourier.Young
