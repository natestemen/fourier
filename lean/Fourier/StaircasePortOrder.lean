import Fourier.PaddedSector

/-!
# From an occupation mask to the ordered exterior word

Give occupied modes the high bit and sort by the resulting key. The
occupied suffix has exactly the same order as the input alphabet.
The vacant prefix can therefore be replaced by the public dummy indices,
including when every slot, or no slot, is occupied.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port
open CliffordT Exterior Exterior.Padding

variable {m k l : ℕ}

def mask (ρ : Fin k → Fin m) : Bits m := fun j => decide (∃ i, ρ i = j)

theorem selected (ρ : Fin k → Fin m) (i : Fin k) : mask ρ (ρ i) = true :=
  decide_eq_true ⟨i,rfl⟩

def score (x : Bits m) (j : Fin m) := j.val + m * (x j).toNat

def output (x : Bits m) (π : Equiv.Perm (Fin m)) (j : Fin m) : ℕ :=
  if x (π j) then score x (π j) else j.val

theorem taken (ρ : Fin k → Fin m) (i : Fin k) : score (mask ρ) (ρ i) = m + (ρ i).val := by
  simp [score,selected,add_comm]

theorem larger (ρ : Fin k → Fin m) (hρ : StrictMono ρ) (i : Fin k) (a : Fin m) :
    score (mask ρ) (ρ i) < score (mask ρ) a ↔ ∃ j, i < j ∧ ρ j = a := by
  by_cases e : ∃ j, ρ j = a
  · obtain ⟨j,rfl⟩ := e
    rw [taken,taken]
    simp [hρ.injective.eq_iff,hρ.lt_iff_lt]
  · rw [taken]
    have hz : mask ρ a = false := decide_eq_false e
    simp only [score,hz,Bool.toNat_false,mul_zero,add_zero]
    exact iff_of_false (by omega) (fun ⟨j,_,h⟩ => e ⟨j,h⟩)

variable {ρ : Fin k → Fin m} (hρ : StrictMono ρ)
  (π : Equiv.Perm (Fin m)) (order : Monotone (score (mask ρ) ∘ π))

include hρ order in
theorem position (i : Fin k) : (π.symm (ρ i)).val = m-k+i.val := by
  let a := π.symm (ρ i)
  have iden : π a = ρ i := π.apply_symm_apply _
  have counts : (Finset.Ioi i).card = (Finset.Ioi a).card := by
    refine Finset.card_bij (fun j _ => π.symm (ρ j)) ?_ ?_ ?_
    · intro j hj
      apply Finset.mem_Ioi.mpr
      by_contra! lt
      have e := order lt
      simp only [Function.comp_apply,Equiv.apply_symm_apply,iden,taken] at e
      exact (Nat.not_le.mpr (Nat.add_lt_add_left (hρ (Finset.mem_Ioi.mp hj)) m)) e
    · exact fun _ _ _ _ e => hρ.injective (π.symm.injective e)
    · intro b hb
      have e := order (Finset.mem_Ioi.mp hb).le
      simp only [Function.comp_apply,iden] at e
      have ne : ρ i ≠ π b := by rw [← iden]; exact π.injective.ne (Finset.mem_Ioi.mp hb).ne
      have st : score (mask ρ) (ρ i) < score (mask ρ) (π b) := by
        rw [taken,score]
        have hn := mt Fin.ext ne
        rw [taken,score] at e
        cases t : mask ρ (π b) <;> simp only [t,Bool.toNat_false,Bool.toNat_true,
          mul_zero,mul_one] at e ⊢ <;> omega
      obtain ⟨j,ij,hj⟩ := (larger ρ hρ i _).mp st
      exact ⟨j,Finset.mem_Ioi.mpr ij,(π.symm_apply_eq).mpr hj⟩
  rw [Fin.card_Ioi,Fin.card_Ioi] at counts
  have size : k ≤ m := by simpa using Fintype.card_le_of_injective ρ hρ.injective
  change a.val = _
  omega

include hρ order in
theorem prefix_value (e : l + k = m) (i : Fin l) :
    output (mask ρ) π (positions e (.inl i)) = i.val := by
  let j := positions e (.inl i)
  have hj : j.val = i.val := rfl
  have hz : mask ρ (π j) = false := by
    apply decide_eq_false
    rintro ⟨u,hu⟩
    have t := position hρ π order u
    rw [hu,Equiv.symm_apply_apply] at t
    omega
  exact (if_neg (by rw [hz]; decide) : output (mask ρ) π j = j.val).trans hj

include hρ order in
theorem suffix_value (e : l + k = m) (i : Fin k) :
    output (mask ρ) π (positions e (.inr i)) = m + (ρ i).val := by
  have iden : positions e (.inr i) = π.symm (ρ i) := by
    apply Fin.ext
    rw [position hρ π order]
    change l + i.val = _
    omega
  rw [iden,output,Equiv.apply_symm_apply,if_pos (selected _ _),taken]

end Fourier.Staircase.Port
