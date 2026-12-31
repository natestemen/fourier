import Fourier.StaircaseCauchyCompact

/-!
# The two ordinary bands and the position of the star

The high band begins at the actual live row count. With the
distinguished column last, the ordinary column ranks are unchanged.
No size-dependent permutation is hidden in the circuit layout.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
variable {I J : Type} [Fintype I] [Fintype J] [LinearOrder I] [LinearOrder J]

theorem rank_strict : StrictMono (rank : I → ℕ) :=
  fun _ _ lt => (Fintype.orderIsoFinOfCardEq I rfl).symm.strictMono lt

structure Terminal (J : Type) [Fintype J] [LinearOrder J] [LinearOrder (Option J)] : Prop where
  ordinary : ∀ j : J, rank (some j) = rank j
  last : rank (none : Option J) = Fintype.card J

theorem terminal [LinearOrder (Option J)] (ordered : StrictMono (some : J → Option J))
    (top : ∀ j : J, (inferInstance : LinearOrder (Option J)).lt (some j) none) : Terminal J := by
  have card := Fintype.card_option (α := J)
  have e : rank (none : Option J) = Fintype.card J := by
    obtain ⟨i,h⟩ := rank_surjective (I := Option J)
      (show Fintype.card J < Fintype.card (Option J) by omega)
    cases i with
    | none => exact h
    | some j =>
      have := rank_strict (top j)
      have := rank_below (none : Option J)
      omega
  refine ⟨?_,e⟩
  let order := Fintype.orderIsoFinOfCardEq J rfl
  let f : Fin (Fintype.card J) → Fin (Fintype.card J) := fun i =>
    ⟨rank (some (order i)),(rank_strict (top (order i))).trans_eq e⟩
  have mono : StrictMono f := fun i j h => rank_strict (ordered (order.strictMono h))
  have size : (Finset.univ : Finset (Fin (Fintype.card J))).card = Fintype.card J := by simp
  have hf := Finset.orderEmbOfFin_unique size (fun i => Finset.mem_univ (f i)) mono
  have hi := Finset.orderEmbOfFin_unique size (fun i => Finset.mem_univ (id i)) strictMono_id
  intro j
  have h := congrArg Fin.val (congrFun (hf.trans hi.symm) (order.symm j))
  change rank (some (order (order.symm j))) = rank j at h
  rw [order.apply_symm_apply] at h
  exact h

variable {N : ℕ} (fit : Fintype.card I + Fintype.card J ≤ N)

theorem left_pos (i : I) : (Deck.positions fit (Sum.inl i)).val = rank i := rfl

theorem right_pos (j : J) : (Deck.positions fit (Sum.inr j)).val =
    Fintype.card I + rank j := rfl

theorem unused {j : Fin N} (pad : Fintype.card I + Fintype.card J ≤ j.val) :
    ¬ ∃ t, Deck.positions fit t = j := by
  rintro ⟨i|i,rfl⟩
  · rw [left_pos] at pad
    have := rank_below i
    omega
  · rw [right_pos] at pad
    have := rank_below i
    omega

theorem two_bands {α : Type} {x y : Fin N → α}
    (left : ∀ i, x (Deck.positions fit (Sum.inl i)) = y (Deck.positions fit (Sum.inl i)))
    (right : ∀ j, x (Deck.positions fit (Sum.inr j)) = y (Deck.positions fit (Sum.inr j)))
    (outside : ∀ i, Fintype.card I + Fintype.card J ≤ i.val → x i = y i) : x = y := by
  funext i
  by_cases h : i.val < Fintype.card I
  · obtain ⟨j,e⟩ := rank_surjective h
    have v : Deck.positions fit (Sum.inl j) = i := Fin.ext ((left_pos fit j).trans e)
    exact v ▸ left j
  by_cases t : i.val - Fintype.card I < Fintype.card J
  · obtain ⟨j,e⟩ := rank_surjective t
    have v : Deck.positions fit (Sum.inr j) = i := Fin.ext (by rw [right_pos,e]; omega)
    exact v ▸ right j
  exact outside i (by omega)

end Compact
end Fourier.Staircase.Cauchy
