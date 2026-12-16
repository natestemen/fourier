import Fourier.SingletonAction
import Fourier.PanelRanks

/-!
# Physical band endpoints and active rank intervals

Restricting any supported image permutation to the occupied ranks of a
singleton seam gives an honest interval permutation. The interval cuts
are exactly the cardinalities of the two geometric endpoint diagrams.
The first tableau action fixes all boxes outside that interval.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Contents Young Strip Young.Cut.Panel Young.StripSeed Equiv

variable {N n m j k a b t : ℕ} {s : Orientation}

def Supported (p : GroupN N) (a b : ℕ) : Prop :=
  ∀ i, i.val < a ∨ b ≤ i.val → p i = i

namespace Supported
variable {p : GroupN N}

theorem inverse (hp : Supported p a b) : Supported p⁻¹ a b := by
  intro i hi
  apply p.injective
  rw [hp i hi]
  exact p.apply_symm_apply i

theorem inside (hp : Supported p a b) (i : Fin N) (lo : a ≤ i.val) (hi : i.val < b) :
    a ≤ (p i).val ∧ (p i).val < b := by
  by_contra e
  have h := hp (p i) (by omega)
  have := p.injective h
  omega

theorem side (hp : Supported p a b) (ht : t ≤ a ∨ b ≤ t) (i : Fin N) :
    (p i).val < t ↔ i.val < t := by
  by_cases h : i.val < a ∨ b ≤ i.val
  · rw [hp i h]
  · have := hp.inside i (by omega) (by omega)
    omega

theorem localize (hp : Supported p a b) (le : a ≤ b) (fit : b ≤ N) :
    ∃ u : GroupN (b-a), (band a N (b-a) (by omega)).embed u = p := by
  let A := band a N (b-a) (by omega)
  have rng (i : Fin (b-a)) : a ≤ (A.slot i).val ∧ (A.slot i).val < b := by
    simp only [A,band]
    omega
  let f (i : Fin (b-a)) : Fin (b-a) :=
    ⟨(p (A.slot i)).val-a,by have := hp.inside _ (rng i).1 (rng i).2; omega⟩
  have he (i : Fin (b-a)) : A.slot (f i) = p (A.slot i) :=
    Fin.ext (Nat.add_sub_of_le (hp.inside _ (rng i).1 (rng i).2).1)
  have inj : Function.Injective f := by
    intro i j eq
    apply A.inj
    apply p.injective
    rw [← he,← he,eq]
  let u := Equiv.ofBijective f ((Fintype.bijective_iff_injective_and_card f).mpr ⟨inj,rfl⟩)
  refine ⟨u,Equiv.ext fun i => ?_⟩
  by_cases h : i ∈ Set.range A.slot
  · obtain ⟨t,rfl⟩ := h
    exact (Perm.extendDomain_apply_image u (Equiv.ofInjective A.slot A.inj) t).trans (he t)
  · have ho : i.val < a ∨ b ≤ i.val := by
      by_contra! e
      exact h ⟨⟨i.val-a,by omega⟩,Fin.ext (Nat.add_sub_of_le e.1)⟩
    exact (Perm.extendDomain_apply_not_subtype u (Equiv.ofInjective A.slot A.inj) h).trans
      (hp i ho).symm

end Supported

open Young.Cut in
theorem prior_stable {p : GroupN (m+k)} (hp : Supported p a b)
    (u : Mask m k) (ht : t ≤ a ∨ b ≤ t) :
    prior (slot (move p u)) t = prior (slot u) t := by
  unfold prior
  symm
  refine Finset.card_bij' (fun i _ => Young.Cut.rank p u i)
    (fun i _ => (Young.Cut.rank p u)⁻¹ i) ?_ ?_ (fun _ _ => ?_) (fun _ _ => ?_)
  · intro i hi
    simpa only [Finset.mem_filter,Finset.mem_univ,move_active,hp.side ht] using hi
  · intro i hi
    obtain ⟨l,rfl⟩ := (Young.Cut.rank p u).surjective i
    simpa only [Finset.mem_filter,Finset.mem_univ,move_active,hp.side ht, (show (Young.Cut.rank p u)⁻¹ ((Young.Cut.rank p u) l) = l from (Young.Cut.rank p u).symm_apply_apply l)] using hi
  · exact (Young.Cut.rank p u).symm_apply_apply _
  · exact (Young.Cut.rank p u).apply_symm_apply _

theorem before_self {f : Fin m → Fin N} (inc : StrictMono f) (i : Fin m) :
    prior f (f i).val = i.val := by
  have h : Finset.univ.filter (fun j => (f j).val < (f i).val) = Finset.Iio i := by
    ext j
    simp only [Finset.mem_filter,Finset.mem_univ,true_and,Finset.mem_Iio]
    exact inc.lt_iff_lt
  rw [prior,h,Fin.card_Iio]

open Young.Cut in
theorem rank_supported {p : GroupN (m+k)} (hp : Supported p a b) (u : Mask m k) :
    Supported (Young.Cut.rank p u) (prior (slot u) a) (prior (slot u) b) := by
  intro i hi
  have h : (slot u i).val < a ∨ b ≤ (slot u i).val := by
    rw [← prior_iff (slots_increasing u),← not_lt,← prior_iff (slots_increasing u)]
    omega
  apply Fin.ext
  rw [← before_self (slots_increasing (move p u)) (Young.Cut.rank p u i),move_active,hp _ h,
    prior_stable hp u (by omega),before_self (slots_increasing u)]

/-- Reading the row edges upwards on the frontier is the reverse of the
increasing rank convention. -/
def rowCut (X : State s n j) (t : ℕ) := (X.shape (n-t+j)).card

theorem rowCut_mono (X : State s n j) : Monotone (rowCut X) := by
  apply monotone_nat_of_le_succ
  intro i
  by_cases hi : i < n
  · have h := (X.link _ _ (seam_row n j hi)).1.le
    rw [show n-(i+1)+j+1 = n-i+j by omega] at h
    exact size_le h
  · simp only [rowCut,Nat.sub_eq_zero_of_le (show n ≤ i by omega),
      Nat.sub_eq_zero_of_le (show n ≤ i+1 by omega),le_refl]

open Young.Cut in
theorem prior_eq (hj : j ≤ n) (X : State s n j) (ht : t ≤ n) :
    prior (slot (mask hj X)) t = rowCut X t := by
  let f := slot (mask hj X)
  have h (i : Fin ((grid s).rank j)) : i.val < prior f t ↔ i.val < rowCut X t := by
    rw [prior_iff (slots_increasing (mask hj X)) t i]
    have lo : (f i).val < n := (f i).isLt.trans_eq (total_rank s hj)
    have m : rowCut X (f i).val ≤ i.val ∧ i.val < rowCut X ((f i).val+1) :=
      (active_slot hj X lo i).mp rfl
    change (f i).val < t ↔ _
    constructor
    · intro e
      exact m.2.trans_le (rowCut_mono X e)
    · intro e
      exact lt_of_not_ge (fun he => e.not_ge ((rowCut_mono X he).trans m.1))
  have lt := prior_le f t
  have le := (row_read X ht).choose
  change prior f t = rowCut X t
  change rowCut X t ≤ (grid s).rank j at le
  rcases lt_trichotomy (prior f t) (rowCut X t) with e|e|e
  · exact ((lt_irrefl _ ) ((h ⟨_,e.trans_le le⟩).mpr e)).elim
  · exact e
  · exact ((lt_irrefl _ ) ((h ⟨_,e.trans_le lt⟩).mp e)).elim

open Young.Cut in
theorem physical_rank {p : GroupN (Total s n j)} (hj : j ≤ n)
    (hp : Supported p a b) (ha : a ≤ b) (hb : b ≤ n) (X : State s n j) :
    Supported (Young.Cut.rank p (mask hj X)) (rowCut X a) (rowCut X b) := by
  have H := rank_supported hp (mask hj X)
  rwa [prior_eq hj X (ha.trans hb),prior_eq hj X hb] at H

end Fourier.RectangleSchedule.UnitGrid
