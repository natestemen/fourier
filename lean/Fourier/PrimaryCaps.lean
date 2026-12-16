import Fourier.PrimaryClosed
import Fourier.PrimaryScales
import Mathlib.Data.List.Forall2

/-!
# Shape-independent capacities for every primary ribbon slot

The last piece in each line is charged its public remainder, not
a full piece. Harmonic padding thus controls the sum of capacities
even if many slots are short or identically empty.
-/

noncomputable section
namespace Fourier.Primary
open Young.Cut.Panel Contents Layout Strip Finset
variable {n b z N : ℕ} {P : Plan n}

def lineCaps (v z i : ℕ) := pieces z (v / (i+1)) (v / (i+1))
def slabCaps (v z k : ℕ) := (List.range k).flatMap (lineCaps v z)
def caps (b z i : ℕ) (d : Orientation) :=
  (List.finRange (Reading.count b)).flatMap (fun _ => slabCaps (w b) z (cap (w b) i d))

theorem caps_lines (m : ℕ) {n : ℕ} (le : n ≤ m) (z : ℕ) :
    List.Forall₂ (· ≤ ·) (pieces z m n) (pieces z m m) := by
  unfold pieces parts
  apply List.rel_map _ (List.forall₂_refl (Rₐ := Eq) _)
  intro i j e
  subst j
  exact min_le_min_left _ (Nat.sub_le_sub_right le _)

theorem flat_bound {α : Type} (s : List α) (f g : α → List ℕ)
    (le : ∀ i, List.Forall₂ (· ≤ ·) (f i) (g i)) :
    List.Forall₂ (· ≤ ·) (s.flatMap f) (s.flatMap g) := by
  induction s with
  | nil => exact .nil
  | cons i is ih => exact List.rel_append (le i) ih

theorem caps_cover (A : Saved P b) (i : Key b) (l : Fin (t b)) (d : Orientation) (z : ℕ) :
    List.Forall₂ (· ≤ ·) (word A i l d z) (caps b z l d) :=
  flat_bound _ _ _ fun r => flat_bound _ _ _ fun k =>
    caps_lines _ (length_fit A i l d r k) z

theorem slabCaps_mass (pos : 0 < z) (v k : ℕ) : (slabCaps v z k).sum = harmonic v k := by
  induction k with
  | zero => simp [slabCaps,harmonic]
  | succ k ih =>
    unfold slabCaps at ih ⊢
    rw [List.range_succ,List.flatMap_append,List.flatMap_cons,List.flatMap_nil,
      List.append_nil,List.sum_append,ih,lineCaps,pieces_sum pos le_rfl,harmonic,
      harmonic,sum_range_succ]

theorem caps_mass (sch : Schedule b) (pos : 0 < z) (l : Fin (t b)) (d : Orientation) :
    (caps b z l d).sum ≤ Reading.count b * (t b * w b) := by
  rw [caps,List.flatMap_def,List.sum_flatten,List.map_map]
  simp only [Function.comp_def,slabCaps_mass pos,List.map_const',List.length_finRange,List.sum_replicate,
    smul_eq_mul]
  exact Nat.mul_le_mul_left _ (harmonic_bound (cap_small sch l d))

theorem slabCaps_length (v z k : ℕ) : (slabCaps v z k).length = slotsPerSlab v z k := by
  induction k with
  | zero => simp [slabCaps,slotsPerSlab]
  | succ k ih =>
    unfold slabCaps slotsPerSlab at ih ⊢
    rw [List.range_succ,List.flatMap_append,List.length_append,ih,sum_range_succ]
    simp [lineCaps]

theorem caps_length (b z i : ℕ) (d : Orientation) :
    (caps b z i d).length = wordSlots b z i d := by
  rw [caps,List.length_flatMap]
  simp only [slabCaps_length,List.map_const',List.length_finRange,List.sum_replicate,
    smul_eq_mul,wordSlots]

def leftCaps (m : Task b) (z : ℕ) :=
  caps b z (m.meeting z).left.band (m.meeting z).left.sign

def rightCaps (m : Task b) (z : ℕ) :=
  caps b z (m.meeting z).right.band (m.meeting z).right.sign

theorem cover_pair (m : Task b) (z : ℕ) (A : Saved P b) :
    List.Forall₂ (· ≤ ·) (leftWord A m z) (leftCaps m z) ∧
      List.Forall₂ (· ≤ ·) (rightWord A m z) (rightCaps m z) :=
  ⟨caps_cover A _ _ _ z,caps_cover A _ _ _ z⟩

theorem same_caps (m : Task b) (sch : Schedule b) (pos : 0 < z) (same : m.same z = true) :
    (leftCaps m z).length * z ≤ Reading.count b * ((t b+1)*w b) ∧
    (rightCaps m z).length * z ≤ Reading.count b * ((t b+1)*w b) := by
  have sizes := choice_bound (w b) z m.val.x.band m.val.y.band
  dsimp only at sizes
  split at sizes
  next =>
    simp only [leftCaps,rightCaps,caps_length]
    exact ⟨same_budget sch _ _ pos sizes.1,same_budget sch _ _ pos sizes.2⟩
  next ne => exact (ne ((m.same_iff z).mp same)).elim

theorem opposite_caps (m : Task b) (sch : Schedule b) (pos : 0 < z)
    (cut : b ≤ z^2) (opp : m.same z = false) :
    (leftCaps m z).length ≤ Reading.count b * (t b+1)*z ∧
    (rightCaps m z).length ≤ Reading.count b * (t b+1)*z := by
  have sizes := choice_bound (w b) z m.val.x.band m.val.y.band
  dsimp only at sizes
  split at sizes
  next eq =>
    have same := (m.same_iff z).mpr eq
    simp [opp] at same
  next =>
    simp only [leftCaps,rightCaps,caps_length]
    exact ⟨mixed_budget sch _ _ pos cut sizes.1,mixed_budget sch _ _ pos cut sizes.2⟩

end Fourier.Primary
