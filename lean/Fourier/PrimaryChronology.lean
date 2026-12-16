import Fourier.PrimaryMixedOrder
import Fourier.PrimaryActiveOrder
import Fourier.PrimaryRates

/-!
# Chronological exterior ledger of the full panel

In a mixed meeting the order is that of the actual run trace. In a
same-sign meeting it is the inverse rectangle, the padded active
program and then the output rectangle. Each invocation has its own
price entry even when two capacities coincide.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Layout Finset
variable {b N : ℕ}

section Generic
variable {α : Type} {I : Finset α} {l : List α}

def enumerate (mem : ∀ i, i ∈ l ↔ i ∈ I) (count : l.length = I.card) :
    Fin I.card ≃ ↥I :=
  let f : Fin I.card → ↥I := fun i =>
    ⟨l.get (i.cast count.symm), (mem _).mp (l.get_mem _)⟩
  Equiv.ofBijective f ((Fintype.bijective_iff_surjective_and_card _).mpr (by
    refine ⟨?_,by simp [Fintype.card_coe]⟩
    intro a
    obtain ⟨i,hi⟩ := List.mem_iff_get.mp ((mem _).mpr a.property)
    refine ⟨i.cast count,Subtype.ext ?_⟩
    simpa [f] using hi))

theorem enumerate_get (mem : ∀ i, i ∈ l ↔ i ∈ I) (count : l.length = I.card)
    (i : Fin I.card) : (enumerate mem count i).val = l.get (i.cast count.symm) := rfl

theorem middle_perm (p q : List α) (k : ℕ) :
    (p.take k ++ q ++ p.drop k).Perm (p ++ q) := by
  rw [List.append_assoc]
  have e : (p.take k ++ (q ++ p.drop k)).Perm (p.take k ++ (p.drop k ++ q)) :=
    List.perm_append_comm.append_left _
  rwa [← List.append_assoc _ (p.drop k),List.take_append_drop] at e

end Generic

def virtualLine (m : Task b) (N : ℕ) : List (Jobs m N) :=
  List.ofFn fun i : Fin (virtualSlots m N) => .inr (.inl i)

def activeLine (m : Task b) (N : ℕ) : List (Jobs m N) :=
  List.ofFn fun i : Fin (activeSlots b) => .inr (.inr i)

def chronology (m : Task b) (N : ℕ) : List (Jobs m N) :=
  if m.same (cutWidth b N) then
    let c := virtualSlots m N / 2
    (virtualLine m N).take c ++ activeLine m N ++ (virtualLine m N).drop c
  else List.ofFn fun i => .inl (mixedOrder m N i)

theorem chronology_count (m : Task b) (N : ℕ) : (chronology m N).length = (jobs m N).card := by
  rw [chronology,jobs]
  split
  · rw [(middle_perm _ _ _).length_eq]
    simp [virtualLine,activeLine]
  · have e := Fintype.card_congr (mixedOrder m N)
    simpa only [List.length_ofFn,card_disjSum,card_empty,add_zero,card_product,card_univ,
      Fintype.card_fin,MixedJobs,Fintype.card_prod] using e

theorem chronology_mem (m : Task b) (N : ℕ) (i : Jobs m N) :
    i ∈ chronology m N ↔ i ∈ jobs m N := by
  rw [chronology,jobs]
  split
  · rw [(middle_perm _ _ _).mem_iff]
    rcases i with i|j|k <;> simp [virtualLine,activeLine,List.mem_ofFn]
  · rcases i with i|j
    · obtain ⟨t,rfl⟩ := (mixedOrder m N).surjective i
      simp [List.mem_ofFn]
    · simp [List.mem_ofFn]

def itinerary (b N : ℕ) : List (Visit b N) :=
  (List.finRange (tasks b).length).flatMap (fun i =>
    (chronology ((tasks b).get i) N).map (Sigma.mk i))

theorem itinerary_mem (v : Visit b N) : v ∈ itinerary b N ↔ v ∈ visits b N := by
  obtain ⟨i,k⟩ := v
  rw [itinerary,List.mem_flatMap,visits,mem_sigma]
  refine ⟨?_,fun h => ⟨i,List.mem_finRange i,List.mem_map.mpr
    ⟨k,(chronology_mem _ _ _).mpr h.2,rfl⟩⟩⟩
  rintro ⟨j,_,h⟩
  obtain ⟨k',h',eq⟩ := List.mem_map.mp h
  cases eq
  exact ⟨mem_univ _,(chronology_mem _ _ _).mp h'⟩

theorem itinerary_count (b N : ℕ) : (itinerary b N).length = (visits b N).card := by
  rw [itinerary,List.length_flatMap,visits,card_sigma]
  simp only [List.length_map,chronology_count]
  rw [← List.ofFn_eq_map,List.sum_ofFn]

def physicalOrder (b N : ℕ) : Order b N :=
  enumerate itinerary_mem (itinerary_count b N)

theorem physicalOrder_get (i : Fin (visits b N).card) :
    (physicalOrder b N i).val = (itinerary b N).get (i.cast (itinerary_count b N).symm) := rfl

end Fourier.Primary
