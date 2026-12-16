import Fourier.PanelSupport
import Fourier.PanelCanonical

/-!
# Uniformity inside the horizontal shuffle orbit

Run labels are nondecreasing on the initial physical positions. Two
ordered matchings with the same hit table differ by a run-preserving
permutation that fixes the active ranks. Run invariance is proved from
the internal transpositions alone.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel
open Equiv Finset

variable {n k N : ℕ} {ι R : Type}

def run (L : Fin N → R) (r : R) := univ.filter (fun t => L t = r)

theorem mem_run (L : Fin N → R) (r : R) (j : Fin N) : j ∈ run L r ↔ L j = r := by simp [run]

def Horizontal (L : Fin N → R) (z : Label N → ℂ) := ∀ r, Positive (run L r) z

private def changed (g : GroupN N) := univ.filter (fun i => g i ≠ i)

private theorem decrease (g : GroupN N) {i : Fin N} (hi : g i ≠ i) :
    (changed (swap i (g i) * g)).card < (changed g).card := by
  apply card_lt_card
  constructor
  · intro j hj
    refine mem_filter.mpr ⟨mem_univ _,fun eq => ?_⟩
    have ne : j ≠ i := fun e => hi (e ▸ eq)
    have neq : j ≠ g i := fun e => ne (g.injective (eq.trans e))
    apply (mem_filter.mp hj).2
    rw [Perm.mul_apply,eq,swap_apply_of_ne_of_ne ne neq]
  · intro le
    have mem := le (show i ∈ changed g from mem_filter.mpr ⟨mem_univ _,hi⟩)
    exact (mem_filter.mp mem).2 (swap_apply_right _ _)

theorem horizontal_fixed {L : Fin N → R} {z : Label N → ℂ} (hz : Horizontal L z)
    (g : GroupN N) (pres : ∀ j, L (g j) = L j) : left g z = z := by
  by_cases one : ∀ i, g i = i
  · rw [show g = 1 from Equiv.ext one,left_one]
  obtain ⟨i,hi⟩ := not_forall.mp one
  let t := swap i (g i)
  have ok (j) : L (t j) = L j := by
    simp only [t,swap_apply_def]
    split_ifs <;> grind
  have eq := horizontal_fixed hz (t*g) (fun j => (ok _).trans (pres j))
  have fixed := hz (L i) i ((mem_run _ _ _).mpr rfl) (g i) ((mem_run _ _ _).mpr (pres i))
  have cancel : t * (t*g) = g := by rw [← mul_assoc,show t*t = 1 from swap_mul_self _ _,one_mul]
  rw [← cancel,left_mul,eq]
  exact fixed
termination_by (changed g).card
decreasing_by exact decrease g hi

variable [Fintype R]

omit [Fintype R] in
theorem total_over [DecidableEq R] (f : Fin n → Fin N) (L : Fin N → R) (D : Finset R) :
    (∑ r ∈ D, mass f (run L r)) = (univ.filter (fun j => L (f j) ∈ D)).card := by
  simp only [mass_filter,mem_run]
  exact sum_card_fiberwise_eq_card_filter _ _ (L ∘ f)

omit [Fintype R] in
theorem run_image (L : Fin N → R) (g : GroupN N) (r : R) :
    run (L ∘ g.symm) r = (run L r).image g := by
  ext i
  rw [mem_run,mem_image]
  exact ⟨fun h => ⟨g⁻¹ i,(mem_run _ _ _).mpr h,by simp⟩,by
    rintro ⟨j,hj,rfl⟩
    simpa using (mem_run _ _ _).mp hj⟩

omit [Fintype R] in
theorem horizontal_image {L : Fin N → R} {z : Label N → ℂ} (hz : Horizontal L z) (g : GroupN N) :
    Horizontal (L ∘ g.symm) (left g z) :=
  fun r => by rw [run_image]; exact positive_transport (hz r) g

theorem same_runs [LinearOrder R] {L : Fin N → R} (inc : Monotone L)
    {f h : Fin n → Fin N} (sf : StrictMono f) (sh : StrictMono h)
    (mass_eq : ∀ r, mass f (run L r) = mass h (run L r)) (j : Fin n) :
    L (f j) = L (h j) := by
  have aux {u v : Fin n → Fin N} (su : StrictMono u) (sv : StrictMono v)
      (e : ∀ r, mass u (run L r) = mass v (run L r)) : L (v j) ≤ L (u j) := by
    by_contra! lt
    let D := univ.filter (· ≤ L (u j))
    have a : Iic j ⊆ univ.filter (fun i => L (u i) ∈ D) := by
      intro i hi
      exact mem_filter.mpr ⟨mem_univ _,mem_filter.mpr
        ⟨mem_univ _,inc (su.monotone (mem_Iic.mp hi))⟩⟩
    have b : univ.filter (fun i => L (v i) ∈ D) ⊆ Iio j := by
      intro i hi
      exact mem_Iio.mpr (lt_of_not_ge fun le => lt.not_ge
        ((inc (sv.monotone le)).trans (mem_filter.mp (mem_filter.mp hi).2).2))
    have eq := total_over u L D
    simp_rw [e] at eq
    rw [total_over] at eq
    have bad := (card_le_card a).trans (eq.ge.trans (card_le_card b))
    rw [Fin.card_Iic,Fin.card_Iio] at bad
    omega
  exact le_antisymm (aux sh sf fun r => (mass_eq r).symm) (aux sf sh mass_eq)

namespace Colors
variable (F : Colors n k ι) (L : Fin (n+k) → R)

def table (a : Mask n k) (r : R) := F.hits a (run L r)

omit [Fintype R] in
theorem route_table (a : Mask n k) (P : Plan (n+k)) :
    F.table (L ∘ P.perm.symm) (F.route P a) = F.table L a := by
  funext r
  rw [table,run_image,route_hits,table]

variable [LinearOrder R] [Fintype ι] {a b : Mask n k}

theorem same_label (inc : Monotone L) (ha : F.Ordered a) (hb : F.Ordered b)
    (same : F.table L a = F.table L b) (t : Fin (n+k)) :
    L (base a t) = L (base b t) := by
  by_cases early : t.val < n
  · let j : Fin n := ⟨_,early⟩
    refine same_runs inc (slots_increasing a) (slots_increasing b) (fun r => ?_) j
    rw [F.active_length,F.active_length,show F.hits a (run L r) = F.hits b (run L r) from congrFun same r]
  · obtain ⟨i,j,rfl⟩ := F.cover t (not_lt.mp early)
    exact same_runs inc (ha i) (hb i) (fun r => congrFun (congrFun same r) i) j

theorem uniform {z : Label (n+k) → ℂ} (hz : Horizontal L z)
    (inc : Monotone L) (ha : F.Ordered a) (hb : F.Ordered b) (same : F.table L a = F.table L b) :
    reverse n k z a = reverse n k z b := by
  let g := base b * (base a)⁻¹
  have fixed : left g z = z := by
    apply horizontal_fixed hz
    intro t
    obtain ⟨u,rfl⟩ := (base a).surjective t
    simp [g]
    exact (F.same_label L inc ha hb same u).symm
  have moveRank : (move g a,rank g a) = (b,1) := by
    apply (pack n k).injective
    rw [decompose,show g * base a = base b from inv_mul_cancel_right _ _]
    rfl
  obtain ⟨hm,hr⟩ := Prod.mk.inj moveRank
  have eq := action_at g (reverse n k z) a
  rw [← acted_reverse,fixed,hm,hr,left_one] at eq
  exact eq.symm

end Colors
end Fourier.Young.Cut.Panel
