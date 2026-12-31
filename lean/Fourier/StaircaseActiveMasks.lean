import Fourier.StaircaseActiveKeys

/-!
# Occupancy bits computed by row comparisons

The only additional Boolean is the pending star at a valley. The rank
order uses the entire free alphabet, independent of exterior degree.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Exterior FiniteExterior

variable {a : Plan} {I : Type} [LinearOrder I] [Fintype I] {k h : ℕ}
    {R S : YoungDiagram}

theorem bit_at (P : Basis I k) (cap : Fintype.card I ≤ a.K) (i : I) :
    Port.occupied a cap P (Ordered.atRank (cap.trans a.covered) i) = true ↔ i ∈ P.val := by
  rw [Port.occupied,Port.mask,decide_eq_true_eq]
  constructor
  · rintro ⟨j,e⟩
    have eq : Exterior.word P j = i :=
      (Fintype.orderIsoFinOfCardEq I rfl).symm.injective (Fin.ext (congrArg (@Fin.val (2^a.height)) e))
    rw [← eq]
    exact P.val.orderEmbOfFin_mem _ j
  · intro e
    rw [← P.val.image_orderEmbOfFin_univ P.property] at e
    obtain ⟨j,_,hj⟩ := Finset.mem_image.mp e
    exact ⟨j,by rw [← hj];rfl⟩

theorem mask_rule (P : Basis I k) (cap : Fintype.card I ≤ a.K)
    (f : I → ℕ) (rule : ℕ → Bool) (empty : rule 0 = false)
    (test : ∀ i, rule (f i+1) = true ↔ i ∈ P.val) :
    Port.occupied a cap P = rule ∘ Ordered.line f (2^a.height) := by
  funext j
  rcases Ordered.entries f j with zero|⟨i,e,_⟩
  · rw [Function.comp_apply,zero,empty,Port.occupied,Port.mask,decide_eq_false_iff_not]
    rintro ⟨i,rfl⟩
    erw [show Port.lane a cap P i = Ordered.atRank (cap.trans a.covered) (Exterior.word P i) from rfl,
      Ordered.at_value f (cap.trans a.covered)] at zero
    omega
  · have equal : Ordered.atRank (cap.trans a.covered) i = j := Fin.ext e
    erw [← equal,Function.comp_apply,Ordered.at_value f (cap.trans a.covered)]
    exact Bool.eq_iff_iff.mpr ((bit_at P cap i).trans (test i).symm)

def columnRule (R M : YoungDiagram) (hit : Bool) (k : ℕ) :=
  if k = 0 then false else if k = 1 then hit
    else decide (M.rowLen (k-2) < R.rowLen (k-2))

def rowRule (S M : YoungDiagram) (k : ℕ) :=
  decide (0 < k ∧ S.rowLen (k-1) < M.rowLen (k-1))

variable (c : Compatible R S) (le : Port.Tail.fixed c ≤ h) (w : (window c).Placement a)

def leftBits (P : (window c).In h) :=
  Port.occupied a (input_cap c w) (Port.Tail.inSet c le P)

def rightBits (Q : (window c).Out h) :=
  Port.occupied a w.size (Port.Tail.outSet c le Q)

def star (P : (window c).In h) := decide ((nodes c).interlaced.star ∈ P.val.val)

theorem column_mask (P : (window c).In h) :
    leftBits c le w P =
      columnRule R (DiagramWindow.incoming c h P).val (star c P) ∘ Ordered.line (column c) (2^a.height) := by
  apply mask_rule _ _ _ _ (by simp [columnRule])
  intro i
  have mem : i ∈ (Port.Tail.inSet c le P).val ↔ colMap c (.inr i) ∈ P.val.val :=
    Exterior.Split.strip_mem (colMap c) ((window c).fullIn (windowNodes c) (windowWeights c) h P) i
  rw [mem]
  cases e : column c i with
  | zero =>
    have eq : colMap c (.inr i) = (nodes c).interlaced.star := key_injective c e
    rw [eq]
    simp [columnRule,star]
  | succ j =>
    rw [incoming_row c P _ j e]
    have := vertical_iff.mp (DiagramWindow.incoming c h P).property.1 j
    simp only [columnRule,Nat.succ_ne_zero,Nat.succ.injEq,↓reduceIte,
      show j+1+1-2 = j by omega,decide_eq_true_eq]
    omega

theorem row_mask (Q : (window c).Out h) :
    rightBits c le w Q =
      rowRule S (DiagramWindow.outgoing c h Q).val ∘ Ordered.line (row c) (2^a.height) := by
  apply mask_rule _ _ _ _ (by simp [rowRule])
  intro i
  have mem : i ∈ (Port.Tail.outSet c le Q).val ↔ i.val ∈ Q.val.val :=
    Exterior.Split.strip_mem (rowMap c) ((window c).fullOut (windowNodes c) h Q) i
  rw [mem,outgoing_row]
  have := vertical_iff.mp (DiagramWindow.outgoing c h Q).property.2.1 (key c i.val)
  simp only [rowRule,row,Nat.add_sub_cancel,Nat.succ_pos,true_and,decide_eq_true_eq]
  omega

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
