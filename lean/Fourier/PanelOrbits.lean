import Fourier.PanelRuns

/-!
# Exact compression of horizontal shuffle orbits

Represent each hit table by one ordered mask. A common square root
accounts for the entire orbit, including the distinct names of repeated
pending colors. This map preserves inner products on the prescribed
character sector. No choice of placement affects the compressed value.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Colors
open Equiv Finset

variable {n k : ℕ} {ι R : Type} (F : Colors n k ι) (L : Fin (n+k) → R)

abbrev Record := Set.range (F.table L)

def record (a : Mask n k) : F.Record L := ⟨F.table L a,a,rfl⟩

def fiber (T : F.Record L) := univ.filter (fun a => F.record L a = T)

theorem mem_fiber {a : Mask n k} {T : F.Record L} : a ∈ F.fiber L T ↔ F.record L a = T := by
  simp [fiber]

def weight (T : F.Record L) := Real.sqrt ((F.fiber L T).card : ℝ)

theorem record_rename (p : F.Names) (a : Mask n k) :
    F.record L (rename (F.relabel p) a) = F.record L a := by
  apply Subtype.ext
  change F.table L _ = F.table L a
  funext r i
  rw [table,table,hit_positions,hit_positions,positions_rename]

theorem has_order (T : F.Record L) : ∃ a, F.record L a = T ∧ F.Ordered a := by
  obtain ⟨a,ha⟩ := T.property
  obtain ⟨p,hp⟩ := F.exists_order a
  exact ⟨_,(F.record_rename L p a).trans (Subtype.ext ha),hp⟩

def chooseMask (T : F.Record L) := (F.has_order L T).choose

theorem choose_record (T : F.Record L) : F.record L (F.chooseMask L T) = T :=
  (F.has_order L T).choose_spec.1

theorem choose_order (T : F.Record L) : F.Ordered (F.chooseMask L T) :=
  (F.has_order L T).choose_spec.2

theorem weight_pos (T : F.Record L) : 0 < F.weight L T := by
  refine Real.sqrt_pos.mpr (Nat.cast_pos.mpr (card_pos.mpr ?_))
  exact ⟨F.chooseMask L T,mem_filter.mpr ⟨mem_univ _,F.choose_record L T⟩⟩

def read (z : Label (n+k) → ℂ) (T : F.Record L) :=
  (F.weight L T : ℂ) • reverse n k z (F.chooseMask L T)

variable [Fintype ι] [Fintype R] [LinearOrder R]
  {z w : Label (n+k) → ℂ} (inc : Monotone L)

include inc in
theorem read_at (h : Horizontal L z) {a : Mask n k} (ha : F.Ordered a) :
    F.read L z (F.record L a) =
      (F.weight L (F.record L a) : ℂ) • reverse n k z a := by
  rw [read,F.uniform L h inc (F.choose_order L (F.record L a)) ha
    (congrArg Subtype.val (F.choose_record L (F.record L a)))]

private theorem unit_phase (p : F.Names) :
    let t := ∏ i, ((Perm.sign (p i) : ℤ) : ℂ)
    conj t * t = 1 := by
  dsimp only
  rw [map_prod,← prod_mul_distrib]
  refine prod_eq_one fun i _ => ?_
  rcases Int.units_eq_one_or (Perm.sign (p i)) with h|h <;> simp [h]

include inc in
theorem same_product (hz : Horizontal L z) (hw : Horizontal L w)
    (az : F.Alternating z) (aw : F.Alternating w) (T : F.Record L)
    (a : Mask n k) (ha : F.record L a = T) (l : Label n) :
    conj (reverse n k z a l) * reverse n k w a l =
      conj (reverse n k z (F.chooseMask L T) l) * reverse n k w (F.chooseMask L T) l := by
  obtain ⟨p,hp⟩ := F.exists_order a
  have eq : F.table L (rename (F.relabel p) a) = F.table L (F.chooseMask L T) :=
    congrArg Subtype.val ((F.record_rename L _ a).trans (ha.trans (F.choose_record L T).symm))
  rw [← F.uniform L hz inc hp (F.choose_order L T) eq,
    ← F.uniform L hw inc hp (F.choose_order L T) eq,
    character (F.fixed p) (F.joint az p),character (F.fixed p) (F.joint aw p)]
  simp only [Pi.smul_apply,smul_eq_mul,map_mul]
  rw [mul_mul_mul_comm,F.unit_phase,one_mul]

include inc in
theorem inner_fiber (hz : Horizontal L z) (hw : Horizontal L w)
    (az : F.Alternating z) (aw : F.Alternating w) (T : F.Record L) (l : Label n) :
    conj (F.read L z T l) * F.read L w T l =
      ∑ a ∈ F.fiber L T, conj (reverse n k z a l) * reverse n k w a l := by
  rw [sum_congr (rfl : F.fiber L T = F.fiber L T) (fun a ha => F.same_product L inc hz hw az aw T a ((F.mem_fiber L).mp ha) l),
    sum_const,nsmul_eq_mul]
  simp only [read,Pi.smul_apply,smul_eq_mul,map_mul,Complex.conj_ofReal]
  rw [mul_mul_mul_comm,← Complex.ofReal_mul,← sq,weight,Real.sq_sqrt (by positivity),
    Complex.ofReal_natCast]

include inc in
theorem read_parseval (hz : Horizontal L z) (hw : Horizontal L w)
    (az : F.Alternating z) (aw : F.Alternating w) :
    (∑ T : F.Record L, ∑ l, conj (F.read L z T l) * F.read L w T l) =
      ∑ t, conj (z t) * w t := by
  have eq := suffix_parseval (reverse n k z) (reverse n k w)
  rw [suffix_reverse,suffix_reverse] at eq
  rw [eq]
  simp_rw [F.inner_fiber L inc hz hw az aw]
  have map : Set.MapsTo (F.record L) (univ : Finset (Mask n k)) (univ : Finset (F.Record L)) :=
    fun _ _ => mem_univ _
  rw [← sum_fiberwise_of_maps_to map]
  refine sum_congr rfl fun T _ => ?_
  rw [sum_comm]
  exact sum_congr (by ext a; simp only [mem_fiber,mem_filter,mem_univ,true_and]) (fun _ _ => rfl)

end Fourier.Young.Cut.Panel.Colors
