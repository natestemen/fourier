import Fourier.PanelTransport

/-!
# Hit columns and active lengths

A record contains a set of physical positions, in particular the
positions of one horizontal run. The entire column of color counts
moves with that record. Its active length is the public length minus
the column sum, even on cuts that are not in a horizontal character.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Finset Equiv

variable {n N k : ℕ}

def mass (f : Fin n → Fin N) (U : Finset (Fin N)) : ℕ :=
  ∑ j, if f j ∈ U then 1 else 0

theorem mass_filter (f : Fin n → Fin N) (U : Finset (Fin N)) :
    mass f U = (univ.filter (fun j => f j ∈ U)).card := by
  rw [mass,← sum_filter]
  simp

theorem mass_image (f : Fin n → Fin N) (hf : Function.Injective f) (U : Finset (Fin N)) :
    mass f U = (univ.image f ∩ U).card := by
  rw [mass_filter,← card_image_of_injective _ hf]
  congr 1
  ext z
  simp only [mem_image,mem_filter,mem_univ,true_and,mem_inter]
  grind

theorem mass_move (f h : Fin n → Fin N) (g : GroupN N) (p : GroupN n)
    (eq : ∀ i, h (p i) = g (f i)) (U : Finset (Fin N)) :
    mass h (U.image g) = mass f U := by
  rw [mass,mass,← Equiv.sum_comp p]
  simp only [eq,g.injective.mem_finset_image]

def segment (N l r : ℕ) := (univ : Finset (Fin N)).filter (fun i => l ≤ i.val ∧ i.val < r)

theorem segment_mass (f : Fin n → Fin N) {l r : ℕ} (le : l ≤ r) :
    mass f (segment N l r) = prior f r - prior f l := by
  have eq : mass f (segment N l r) + prior f l = prior f r := by
    rw [mass,prior,prior,card_eq_sum_ones,card_eq_sum_ones,sum_filter,sum_filter,← sum_add_distrib]
    refine sum_congr rfl fun i _ => ?_
    simp only [segment,mem_filter,mem_univ,true_and]
    split_ifs <;> omega
  omega

namespace Plan
variable (P : Plan N) (f : Fin n → Fin N)

def X := segment N P.a P.b
def Y := segment N P.b P.c
def initial := segment N 0 P.a

theorem restricted_x : (P.onList f).x = mass f P.X := (segment_mass f P.ab).symm
theorem restricted_y : (P.onList f).y = mass f P.Y := (segment_mass f P.bc).symm
theorem restricted_start : (P.onList f).a = mass f P.initial := by
  rw [initial,segment_mass f (Nat.zero_le _)]
  simp [onList,prior]

end Plan

namespace Colors
variable {ι : Type} (F : Colors n k ι) (P : Plan (n+k)) (a : Mask n k)

def hits (U : Finset (Fin (n+k))) (i : ι) := mass (F.occurrence a i) U

theorem hit_positions (U : Finset (Fin (n+k))) (i : ι) :
    F.hits a U i = (F.positions a i ∩ U).card :=
  mass_image _ (F.occ_inj a i) U

theorem route_hits (U : Finset (Fin (n+k))) :
    F.hits (F.route P a) (U.image P.perm) = F.hits a U := by
  funext i
  exact mass_move _ _ _ _ (F.move_occurrence P a i) U

theorem route_length (U : Finset (Fin (n+k))) :
    mass (slot (F.route P a)) (U.image P.perm) = mass (slot a) U :=
  mass_move _ _ _ _ (F.at_active P a) U

variable [Fintype ι]

theorem partition (U : Finset (Fin (n+k))) :
    mass (slot a) U + (∑ i, F.hits a U i) = U.card := by
  have eq : (∑ t, if t ∈ U then 1 else 0) = U.card := by
    rw [← sum_filter]
    simp
  rw [← eq,← Equiv.sum_comp (base a),← Equiv.sum_comp F.address,
    Fintype.sum_sum_type,Fintype.sum_sigma]
  rfl

theorem active_length (U : Finset (Fin (n+k))) :
    mass (slot a) U = U.card - ∑ i, F.hits a U i := by
  have := F.partition a U
  omega

theorem exponent_eq :
    F.exponent P a = ∑ i, F.hits a P.X i * F.hits a P.Y i := by
  simp only [exponent,countX,countY,Plan.restricted_x,Plan.restricted_y,hits]

theorem active_x :
    (P.onList (slot a)).x = P.X.card - ∑ i, F.hits a P.X i := by
  rw [Plan.restricted_x,F.active_length]

theorem active_y :
    (P.onList (slot a)).y = P.Y.card - ∑ i, F.hits a P.Y i := by
  rw [Plan.restricted_y,F.active_length]

theorem active_start :
    (P.onList (slot a)).a = P.initial.card - ∑ i, F.hits a P.initial i := by
  rw [Plan.restricted_start,F.active_length]

end Colors
end Fourier.Young.Cut.Panel
