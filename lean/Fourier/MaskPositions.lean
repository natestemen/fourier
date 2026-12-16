import Fourier.ColumnNorm

/-!
# Canonical representatives for physical signed assignments

Two deletion masks put the active image labels in the same places
exactly when they differ by a unique renaming of the pending labels.
This gives a disjoint family of assignment vectors together with a
reconstruction formula for every vector with the prescribed character.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut
open Contents Strip Equiv SignedInduction.Stream

variable {m k : ℕ}

/-- All permutations fixing the active slots arise from the same tail band. -/
theorem tail_surjective {b : GroupN (m+k)} (hb : Tail m k b) :
    ∃ p : GroupN k, (tailBand m k).embed p = b := by
  let A := tailBand m k
  have late (i : Fin k) : m ≤ (b (A.slot i)).val := by
    by_contra! h
    let j : Fin m := ⟨_,h⟩
    have e := b.injective (show b (A.slot i) = b (j.castAdd k) from (hb j).symm)
    exact (Nat.not_lt_of_ge (tail_late i)) (e ▸ (show (j.castAdd k).val < m from j.isLt))
  let f : Fin k → Fin k := fun i => ⟨(b (A.slot i)).val-m,by have := late i; omega⟩
  have he (i : Fin k) : A.slot (f i) = b (A.slot i) :=
    Fin.ext (Nat.add_sub_of_le (late i))
  have inj : Function.Injective f := by
    intro i j e
    apply A.inj
    apply b.injective
    rw [← he,← he,e]
  let p := Equiv.ofBijective f (Finite.injective_iff_bijective.mp inj)
  refine ⟨p,Equiv.ext fun i => ?_⟩
  by_cases hi : i.val < m
  · let j : Fin m := ⟨_,hi⟩
    exact (tail_fixed p j).trans (hb j).symm
  · let j : Fin k := ⟨i.val-m,by omega⟩
    have e : i = A.slot j := Fin.ext (Nat.add_sub_of_le (le_of_not_gt hi)).symm
    rw [e]
    exact (show A.embed p (A.slot j) = A.slot (p j) from
      Perm.extendDomain_apply_image _ (Equiv.ofInjective A.slot A.inj) j).trans (he j)

theorem same_slots (a b : Mask m k) :
    slot a = slot b ↔ ∃ p : GroupN k, rename ((tailBand m k).embed p) a = b := by
  constructor
  · intro h
    have hb : Tail m k ((base a)⁻¹ * base b) := by
      intro i
      have e : base a (i.castAdd k) = base b (i.castAdd k) := congrFun h i
      rw [Perm.mul_apply,← e]
      exact (base a).symm_apply_apply _
    obtain ⟨p,hp⟩ := tail_surjective hb
    refine ⟨p,base_injective ?_⟩
    rw [base_rename (tail_fixed p),hp,mul_inv_cancel_left]
  · rintro ⟨p,rfl⟩
    funext i
    rw [slot,slot,base_rename (tail_fixed p),Perm.mul_apply,tail_fixed]

abbrev Positions (m k : ℕ) := Set.range (slot (n := m) (k := k))

def representative (u : Positions m k) : Mask m k := u.property.choose

theorem rep_slot (u : Positions m k) : slot (representative u) = u.val :=
  u.property.choose_spec

def positions (a : Mask m k) : Positions m k := ⟨slot a,a,rfl⟩

theorem rep_rename (b : Mask m k) : ∃ p : GroupN k,
    rename ((tailBand m k).embed p) (representative (positions b)) = b :=
  (same_slots _ _).mp (rep_slot _)

theorem assignment_off (s : Orientation) {u : Positions m k} {b : Mask m k}
    (hne : u ≠ positions b) : assignment s (representative u) b = 0 := by
  refine Finset.sum_eq_zero fun p _ => if_neg fun he => hne (Subtype.ext ?_)
  exact (rep_slot u).symm.trans ((same_slots _ _).mpr ⟨p,he⟩)

/-- The square root cancels the common normalization of an assignment. -/
theorem assignment_reconstruct (s : Orientation) (f : Mask m k → ℂ)
    (ch : ∀ p : GroupN k, ∀ a, f (rename ((tailBand m k).embed p) a) =
      (s.character p : ℂ) * f a) (b : Mask m k) :
    (∑ u : Positions m k, (assignment s (representative u) b : ℂ) *
      ((Real.sqrt (k.factorial : ℝ) : ℂ) * f (representative u))) = f b := by
  rw [Fintype.sum_eq_single (positions b)]
  · obtain ⟨p,hp⟩ := rep_rename b
    have ha := assignment_at s (representative (positions b)) p
    rw [hp] at ha
    have e := ch p (representative (positions b))
    rw [hp] at e
    rw [e,ha,Complex.ofReal_div,← mul_assoc,div_mul_cancel₀]
    exact_mod_cast (Real.sqrt_pos.mpr (Nat.cast_pos.mpr (Nat.factorial_pos k) :
      (0 : ℝ) < k.factorial)).ne'
  · intro u hu
    rw [assignment_off s hu,Complex.ofReal_zero,zero_mul]

end Fourier.Young.Cut
