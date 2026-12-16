import Fourier.PanelColors

/-!
# Whole-list exchanges on the actual virtual Young cut

A pending color may occur in both panels arbitrarily many times.
For each color, canonical order is restored by the inverse of its
stable rank exchange. The product of all resulting signs is the
dot-product phase. The other tableau index remains untouched.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Colors
open Equiv Finset

variable {n k : ℕ} {ι : Type} (F : Colors n k ι) (P : Plan (n+k)) (a : Mask n k)

def occurrence (i : ι) (j : Fin (F.length i)) : Fin (n+k) :=
  base a ((F.band i).slot j)

theorem occ_inj (i : ι) : Function.Injective (F.occurrence a i) :=
  (base a).injective.comp (F.band i).inj

def Ordered : Prop := ∀ i, StrictMono (F.occurrence a i)

def inverseRanks : F.Names := fun i => (P.onList (F.occurrence a i)).perm⁻¹

def route := rename (F.relabel (F.inverseRanks P a)) (move P.perm a)

theorem at_active (i : Fin n) :
    slot (F.route P a) ((P.onList (slot a)).perm i) = P.perm (slot a i) := by
  rw [← Plan.rank_action,route,slot,base_rename (F.fixed _),Perm.mul_apply,F.fixed]
  exact move_active _ _ _

theorem at_pending (i : ι) (j : Fin (F.length i)) :
    F.occurrence (F.route P a) i j =
      P.perm (F.occurrence a i ((P.onList (F.occurrence a i)).perm⁻¹ j)) := by
  unfold occurrence route
  rw [base_rename (F.fixed _),Perm.mul_apply,F.on_band,move_pending _ _ _ (F.late _ _)]
  rfl

theorem move_occurrence (i : ι) (j : Fin (F.length i)) :
    F.occurrence (F.route P a) i ((P.onList (F.occurrence a i)).perm j) =
      P.perm (F.occurrence a i j) := by
  rw [at_pending]; simp

theorem ordered_route (ha : F.Ordered a) : F.Ordered (F.route P a) := by
  intro i
  unfold StrictMono
  simp only [at_pending]
  exact P.sorted (ha i)

def positions (i : ι) := univ.image (F.occurrence a i)

theorem route_positions (i : ι) :
    F.positions (F.route P a) i = (F.positions a i).image P.perm := by
  ext z
  rw [positions,positions,image_image,mem_image,mem_image]
  constructor
  · rintro ⟨j,_,rfl⟩
    exact ⟨_,mem_univ _,(F.at_pending P a i j).symm⟩
  · rintro ⟨j,_,rfl⟩
    exact ⟨_,mem_univ _,F.move_occurrence P a i j⟩

variable [Fintype ι]

def countX (i : ι) := (P.onList (F.occurrence a i)).x
def countY (i : ι) := (P.onList (F.occurrence a i)).y

def exponent := ∑ i, F.countX P a i * F.countY P a i

theorem phase :
    (∏ i, ((Perm.sign (F.inverseRanks P a i) : ℤ) : ℂ)) = (-1 : ℂ) ^ F.exponent P a := by
  rw [exponent,← prod_pow_eq_pow_sum]
  refine prod_congr rfl fun i _ => ?_
  rw [inverseRanks,Perm.sign_inv,Plan.sign,countX,countY]
  change (((-1 : ℤ) ^ _ : ℤ) : ℂ) = _
  rw [Int.cast_pow, Int.cast_neg, Int.cast_one]

/-- Exact cut transport. This is a statement about a Young vector on
all shapes. It applies at every matching, with the routed mask canonical
whenever the initial mask was. -/
theorem transport {z : Label (n+k) → ℂ} (hz : F.Alternating z) :
    reverse n k (left P.perm z) (F.route P a) =
      ((-1 : ℂ) ^ F.exponent P a) •
        left (P.onList (slot a)).perm (reverse n k z a) := by
  rw [← F.phase,← Plan.rank_action]
  exact transported (F.fixed _) (F.joint hz _) P.perm a

end Fourier.Young.Cut.Panel.Colors
