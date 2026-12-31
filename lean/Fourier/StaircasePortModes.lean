import Fourier.StaircasePortOrder

/-!
# The two classical functions needed at the exterior ports

All rank words have the physical seed width. To reconstruct the mask,
query the occupied list at keys N through 2N−1. The padded entries
cannot answer such a request. Each nonzero response is exactly one.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port
open CliffordT Exterior Exterior.Padding FiniteExterior

variable (a : Plan) {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Basis α k)

def lane (i : Fin k) : Fin (2^a.height) :=
  (Antisym.rank (word P i)).castLE (ca.trans a.covered)

theorem increasing : StrictMono (lane a ca P) := by
  intro i j lt
  exact (Fintype.orderIsoFinOfCardEq α rfl).symm.strictMono
    ((P.val.orderEmbOfFin P.property).strictMono lt)

def occupied := mask (lane a ca P)

def bank : Antisym.Labels a.height (Antisym.bits a) :=
  Antisym.labels a ca ∘ word (Padding.fill (Antisym.extent a hk) P)

theorem dummy_at (i : Fin (2^a.height-k)) :
    (bank a ca hk P (positions (Antisym.extent a hk) (.inl i))).val = i.val := by
  rw [bank,Function.comp_apply,filled,front]
  rfl

theorem real_at (i : Fin k) :
    (bank a ca hk P (positions (Antisym.extent a hk) (.inr i))).val =
      2^a.height + (lane a ca P i).val := by
  rw [bank,Function.comp_apply,filled,back]
  rfl

theorem sorted_bank (π : Equiv.Perm (Fin (2^a.height)))
    (order : Monotone (score (occupied a ca P) ∘ π)) (j : Fin (2^a.height)) :
    output (occupied a ca P) π j = (bank a ca hk P j).val := by
  obtain ⟨i|i,rfl⟩ := (positions (Antisym.extent a hk)).surjective j
  · rw [dummy_at]
    exact prefix_value (increasing a ca P) π order _ i
  · rw [real_at]
    exact suffix_value (increasing a ca P) π order _ i

theorem injective : Function.Injective (bank a ca hk P) :=
  (Antisym.labels a ca).injective.comp
    ((Padding.fill (Antisym.extent a hk) P).val.orderEmbOfFin _).injective

theorem contains (j : Fin (2^a.height)) :
    (∃ i, (bank a ca hk P i).val = 2^a.height + j.val) ↔ occupied a ca P j = true := by
  rw [occupied,mask,decide_eq_true_eq]
  constructor
  · rintro ⟨i,hi⟩
    obtain ⟨u|u,rfl⟩ := (positions (Antisym.extent a hk)).surjective i
    · rw [dummy_at] at hi
      omega
    · rw [real_at] at hi
      exact ⟨u,Fin.ext (Nat.add_left_cancel hi)⟩
  · rintro ⟨i,rfl⟩
    exact ⟨_,real_at a ca hk P i⟩

theorem query (j : Fin (2^a.height)) :
    (∑ i, if (bank a ca hk P i).val = 2^a.height + j.val then 1 else 0) =
      (occupied a ca P j).toNat := by
  by_cases e : occupied a ca P j = true
  · obtain ⟨i,hi⟩ := (contains a ca hk P j).mpr e
    rw [Finset.sum_eq_single i,e,if_pos hi]
    · rfl
    · intro u _ ne
      exact if_neg fun hu => ne (injective a ca hk P (Fin.ext (hu.trans hi.symm)))
    · simp
  · have absent := not_exists.mp (mt (contains a ca hk P j).mp e)
    simp [absent,Bool.eq_false_iff.mpr e]

theorem width : a.height + 1 ≤ Antisym.bits a := by
  have lo : 2^a.height < 2^a.round.f := Layout.ceilLog_cover (a.round.K+1)
  have lt := (Nat.pow_lt_pow_iff_right (by decide : (1:ℕ) < 2)).mp lo
  have := a.round.width_bound
  have := a.round.size_pos
  unfold Antisym.bits Antisym.seedBits
  omega

end Fourier.Staircase.Port
