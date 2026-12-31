import Fourier.StaircaseWeightBank

/-!
# Simultaneous signs of all runs in the new bank

A run is the actual row or column of the selected band. The conditions
below hold on each amplitude with all other saved labels fixed, including
when these labels are on the other axis of the permutation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading Strip Young Carrier.Circuit Contents.Reading.Bank

variable {n w : ℕ} {I X : Type} {k : I → ℕ}

/-- A complete band has the claimed one-dimensional character on every
run, with the rest of the block in its prescribed reading order. -/
theorem seed_sign (A : Shape n) (d : ℕ → Orientation) (D : Action n X)
    {J : Tableau A → X → ℂ} (h : Intertwines D J) {j : ℕ} (hj : j < ranks w)
    (i : ℕ) (g : GroupN (Reading.length (d j) (diagram A j).val i)) :
    intervalAction A D j ((Reading.run (d j) (diagram A j) i).embed g) (J (seeds w d A)) =
      ((d j).character g : ℂ) • J (seeds w d A) := by
  let U := seeds w d A
  let T := seed (d j) (diagram A j)
  have ref : ∀ t, U.box (place A j t) = Band.translate (first j) 0 (T.box t) :=
    chunk_box A d j hj
  let cover := Band.covers_of_reference U (first j) 0 T ref
  let B : Band (diagram A j) A := Band.ofTranslate U (first j) 0
    (offset := offset .horizontal A.val (first j)) (slot := place A j) (fun _ => rfl) cover
  have current : B.fill T = seeds w d A :=
    Band.ofTranslate_reference _ _ _ _ _ _ ref
  have sub : Intertwines (intervalAction A D j) (J ∘ B.fill) := by
    rw [same_action A D j B rfl]
    exact restrict_band B h
  rw [← current]
  apply (sub ((Reading.run (d j) (diagram A j) i).embed g) T).trans
  erw [Fintype.sum_eq_single T]
  · erw [show (representation (area A j)).rep (diagram A j) ((Reading.run (d j) (diagram A j) i).embed g) T T = (d j).character g by
      exact (run_character _ _ _ g T).trans (if_pos rfl)]
    rfl
  · intro x hne
    erw [show (representation (area A j)).rep (diagram A j) ((Reading.run (d j) (diagram A j) i).embed g) x T = 0 by
      exact (run_character _ _ _ g x).trans (if_neg hne)]
    simp

namespace Bank
variable {D : Family k X} (d : Directions I)

/-- A single saved block stays in its carrier after every other block
is extracted. The proof uses disjointness on equal axes and covariance
on opposite axes through the same independence hypothesis. -/
theorem prepared (w : ℕ) (law : ∀ i, Law (D i)) (ind : Independent D)
    (is : List I) (nd : is.Nodup) (m : MemoryFile k) (v : X → ℂ)
    (i : I) (hi : i ∈ is) (a : Index (k i)) (ha : m i = some a) :
    ∃ J : Tableau a.1 → X → ℂ, Intertwines (D i) J ∧
      saveAll w D d is v m = J (seeds w (d i) a.1) := by
  induction is generalizing m with
  | nil => simp at hi
  | cons j js ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    by_cases eq : i = j
    · subst j
      let z := saveAll w D d js v (Function.update m i none)
      let S : (X → ℂ) →ₗ[ℂ] X → ℂ := scale a.1 • LinearMap.id
      have ac : Across (D i) (D i) S := fun g u => (D i g).map_smul _ _
      have it := carry S (orbit_copy (D i) z (law i) a.2) (fun g t => ac g _)
      refine ⟨_,it,?_⟩
      change saved (D i) (seeds w (d i)) z (m i) = _
      rw [ha,saved_at _ _ _ (law i)]
      rfl
    have other := (List.mem_cons.mp hi).resolve_left eq
    obtain ⟨J,c,eq'⟩ := ih nd (Function.update m j none) other
      (by rwa [Function.update_of_ne eq])
    let T := select w D d j m
    have ac : Across (D i) (D i) T := select_across d law ind eq m
    refine ⟨T ∘ J,carry T c (fun g t => ac g (J t)),?_⟩
    exact congrArg T eq'

theorem missing (w : ℕ) (law : ∀ i, Law (D i)) (m : MemoryFile k) (v : X → ℂ)
    (p : I) (is : List I) (hp : p ∈ is) (ha : m p = none) :
    saveAll w D d is v m = 0 := by
  induction is generalizing m with
  | nil => simp at hp
  | cons i is ih =>
    simp only [saveAll]
    by_cases eq : p = i
    · subst i
      rw [ha,saved_none _ _ _ (law p)]
    rw [ih (Function.update m i none) ((List.mem_cons.mp hp).resolve_left eq) (by rwa [Function.update_of_ne eq]),map_zero]
    rfl

theorem signed (w : ℕ) (law : ∀ i, Law (D i)) (ind : Independent D)
    (is : List I) (nd : is.Nodup) (m : MemoryFile k) (v : X → ℂ)
    (p : I) (hp : p ∈ is) (a : Index (k p)) (ha : m p = some a)
    {j : ℕ} (hj : j < ranks w) (i : ℕ)
    (g : GroupN (Reading.length (d p j) (diagram a.1 j).val i)) :
    intervalAction a.1 (D p) j ((Reading.run (d p j) (diagram a.1 j) i).embed g)
      (saveAll w D d is v m) =
        ((d p j).character g : ℂ) • saveAll w D d is v m := by
  obtain ⟨J,c,h⟩ := prepared d w law ind is nd m v p hp a ha
  rw [h]
  exact seed_sign _ _ _ c hj i g

end Bank
end Fourier.Staircase.Bands
