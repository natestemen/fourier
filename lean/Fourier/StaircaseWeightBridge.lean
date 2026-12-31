import Fourier.StaircaseReduction
import Fourier.StaircaseWeightOrder
import Fourier.StaircaseWeightTurns

/-!
# Linking chronological requests and the public recursive budget

The ranked list determines the action on the ideal state, the size of each
selected band, and the ordered public child calls. The last of these is
independent of the shape, even when empty bands are present.
-/

namespace Fourier.Staircase

theorem FitsCalls.of_order {c : Call} {cs : List Call}
    (h : cs.Subperm (orderedChildren c)) : FitsCalls c cs := by
  obtain ⟨ys,order,sub⟩ := h.trans (ordered_perm c).symm.subperm
  exact ⟨ys,sub,order⟩

theorem FitsCalls.ordered (c : Call) : FitsCalls c (orderedChildren c) :=
  .of_order (.refl _)

theorem FitsCalls.adjoint {c : Call} {cs : List Call} (h : FitsCalls c cs) :
    FitsCalls c cs.reverse := by
  obtain ⟨ys,sub,order⟩ := h
  exact ⟨ys,sub,order.trans (List.reverse_perm _).symm⟩

noncomputable section
namespace Bands
open Contents Contents.Reading Strip Carrier.Circuit

variable {n w : ℕ} {X : Type} (A : Shape n)

/-- A band number and its zero-based position in the extraction schedule. -/
def jobs (w : ℕ) := (ranked A w).zipIdx

theorem job_fit (fit : n ≤ w) {j i : ℕ} (h : (j,i) ∈ jobs A w) :
    area A j ≤ w / (i+1) := by
  obtain ⟨_,hi,e⟩ := List.mem_zipIdx h
  simp only [Nat.zero_add,Nat.sub_zero] at hi e
  exact e.symm ▸ ranked_fit A fit i hi

theorem job_calls (N w : ℕ) :
    ((jobs A w).flatMap fun x => pair N (w/(x.2+1))) = batch N w (ranks w) := by
  have h : (jobs A w).map Prod.snd = List.range (ranks w) := by
    rw [jobs,List.zipIdx_map_snd,ranked_length,List.range_eq_range']
  rw [batch, ← h,List.flatMap_map]

theorem job_action (d e : ℕ → Orientation)
    (D : Action n X) (J : Tableau A → X → ℂ)
    (fit : n ≤ w) (h : Intertwines D J) :
    sweep A d e D ((jobs A w).map Prod.fst) (put () (J (chunk A d (ranks w)))) =
      put () (J (chunk A e (ranks w))) := by
  rw [jobs,List.zipIdx_map_fst]
  exact ranked_change _ _ _ _ _ fit h

end Bands
end
end Fourier.Staircase
