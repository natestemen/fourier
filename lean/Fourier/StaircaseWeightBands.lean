import Fourier.StaircaseWeightSchedule
import Fourier.ReadingCaps

/-!
# Ranking the actual dyadic bands of a saved shape

The comparator uses the original band number as a tie breaker. Every
physical band appears once. Its slots in the original tableau are unchanged
when its rank is used to select the capacity of an extraction.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Bands
open Contents Contents.Reading

variable {n w : ℕ} (A : Shape n)

def area (j : ℕ) := (Reading.block A j).card

theorem prefix_area (t : ℕ) :
    ((List.range t).map (area A)).sum = offset .horizontal A.val (first t) := by
  induction t with
  | zero => simp [first,offset]
  | succ t ih =>
    rw [List.range_succ, List.map_append, List.sum_append, List.map_singleton, List.sum_singleton,
      ih]
    exact block_size A t

theorem all_areas (fit : n ≤ w) : ((List.range (ranks w)).map (area A)).sum = n := by
  rw [prefix_area]
  exact band_end A fit Nat.lt_log2_self

/-- The comparator keeps the original order of equal-area bands. -/
def before (i j : ℕ) : Bool :=
  decide (area A j < area A i ∨ (area A j = area A i ∧ i ≤ j))

def ranked (w : ℕ) : List ℕ := (List.range (ranks w)).mergeSort (before A)

theorem ranked_perm (w : ℕ) : (ranked A w).Perm (List.range (ranks w)) :=
  List.mergeSort_perm _ _

theorem ranked_nodup (w : ℕ) : (ranked A w).Nodup :=
  (ranked_perm A w).nodup_iff.mpr List.nodup_range

theorem ranked_length (w : ℕ) : (ranked A w).length = ranks w :=
  (ranked_perm A w).length_eq.trans List.length_range

theorem ranked_mem (w j : ℕ) : j ∈ ranked A w ↔ j < ranks w :=
  (ranked_perm A w).mem_iff.trans List.mem_range

theorem ordered (w : ℕ) : (ranked A w).Pairwise (fun i j =>
    area A j < area A i ∨ (area A j = area A i ∧ i ≤ j)) := by
  have trans : ∀ (a b c : ℕ), before A a b = true → before A b c = true →
      before A a c = true := by
    intro a b c
    simp only [before,decide_eq_true_eq]
    omega
  have total : ∀ (a b : ℕ), (before A a b || before A b a) = true := by
    intro a b
    simp only [before,Bool.or_eq_true,decide_eq_true_eq]
    omega
  exact (List.pairwise_mergeSort trans total _).imp (fun h => of_decide_eq_true h)

/-- The capacity bound now refers to the actual shape of the selected band. -/
theorem ranked_fit (fit : n ≤ w) (i : ℕ) (hi : i < (ranked A w).length) :
    area A (ranked A w)[i] ≤ w / (i+1) := by
  have order : ((ranked A w).map (area A)).Pairwise (fun x y => y ≤ x) :=
    List.pairwise_map.mpr ((ordered A w).imp (by intro a b h; omega))
  have total := ((ranked_perm A w).map (area A)).sum_eq.trans (all_areas A fit)
  have h := rankCapacity order (total.trans_le fit) i (by simpa using hi)
  rwa [List.getElem_map] at h

private theorem locate_prefix (t : ℕ) (i : Fin n)
    (h : i.val < offset .horizontal A.val (first t)) :
    ∃ j < t, ∃ k, place A j k = i := by
  induction t with
  | zero => simp [first,offset] at h
  | succ t ih =>
    by_cases early : i.val < offset .horizontal A.val (first t)
    · obtain ⟨j,hj,k,hk⟩ := ih early
      exact ⟨j, by omega,k,hk⟩
    rw [← block_size] at h
    refine ⟨t,by omega,⟨i.val - offset .horizontal A.val (first t),?_⟩,Fin.ext ?_⟩
    · change i.val - offset .horizontal A.val (first t) < (Reading.block A t).card
      omega
    · change offset .horizontal A.val (first t) + (i.val - offset .horizontal A.val (first t)) = _
      omega

theorem locate (fit : n ≤ w) (i : Fin n) : ∃ j < ranks w, ∃ k, place A j k = i :=
  locate_prefix A (ranks w) i (by rw [ranks,band_end A fit Nat.lt_log2_self]; exact i.isLt)

end Fourier.Staircase.Bands
