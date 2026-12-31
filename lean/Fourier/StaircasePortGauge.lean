import Fourier.StaircasePortWeight
import Fourier.StaircaseSweepBasis

/-!
# One common phase for all degrees of freedom of a sector

Both exterior ports may be multiplied by the same scalar of modulus one.
The shared scalar contains the complete contributions of the forced
modes. Only the free-mode signs and one degree bit survive in hardware.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Tail
open DiagramWindow Exterior Sweep

variable {R S : YoungDiagram} (c : Compatible R S) {h : ℕ}

def factor := χ (∑ w : (window c).Forced, r c (rowMap c (.inl w)))

def common (k : ℕ) := factor c * χ (fixed c) ^ k

theorem common_norm (k : ℕ) : ‖common c k‖ = 1 := by
  rw [common,factor,norm_mul,norm_pow,norm,norm,one_pow,one_mul]

theorem forced_in (le : fixed c ≤ h) :
    χ (h + ∑ w : (window c).Forced, l c h (colMap c (.inl w))) =
      factor c * χ (residual c h) := by
  rw [add,distribute]
  simp only [paired,Finset.prod_mul_distrib,Finset.prod_const,Finset.card_univ,← distribute]
  have eq : χ (h:ℤ) * (-1)^(fixed c) = χ (residual c h) := by
    rw [← nat,← add,← drop,← Nat.cast_sub le]
  rw [← mul_assoc,eq,mul_comm,factor]

theorem shuffle {k : ℕ} (u : Fin k → ℕ) :
    prefixSign c u = χ (∑ i, (beforeRow c (u i) : ℤ)) := by
  rw [prefixSign_eq,← Nat.cast_sum,nat]

def inSet (le : fixed c ≤ h) (P : (window c).In h) :=
  (window c).freeIn (windowNodes c) (windowWeights c) le P

def outSet (le : fixed c ≤ h) (Q : (window c).Out h) :=
  (window c).freeOut (windowNodes c) le Q

theorem left (le : fixed c ≤ h) (P : (window c).In h) :
    Marks.phaseIn c (some (view c)) le P =
      common c (residual c h) * (χ (residual c h) *
        ∏ i, χ (colWeight c (residual c h) (word (inSet c le P) i))) := by
  let p := (view c).pWord P
  have el : ((Marks.before c h (some (view c)) P : ℤ) : ℂ) =
      χ (h + ∑ i, l c h (word P.val i)) := reduce_col (view c).B p
  have es : (∑ i, l c h (word P.val i)) =
      (∑ w : (window c).Forced, l c h (colMap c (.inl w))) +
      ∑ i, l c h (colMap c (.inr (word (inSet c le P) i))) :=
    split_sum (colMap c) ((window c).fullIn (windowNodes c) (windowWeights c) h P) (l c h)
  rw [Marks.phaseIn,el,es,← add_assoc,add,forced_in c le,shuffle,mul_assoc,← add,
    ← Finset.sum_add_distrib,distribute]
  have ee (j : Fin (residual c h)) :
      χ (l c h (colMap c (.inr (word (inSet c le P) j))) + beforeRow c (inKeys c le P j)) =
        χ (fixed c) * χ (colWeight c (residual c h) (word (inSet c le P) j)) :=
    col_fee c le _
  simp only [ee,Finset.prod_mul_distrib,Finset.prod_const,Finset.card_univ,Fintype.card_fin,common]
  ring

theorem right (le : fixed c ≤ h) (Q : (window c).Out h) :
    Marks.phaseOut c (some (view c)) le Q =
      common c (residual c h) *
        ∏ i, χ (rowWeight c (word (outSet c le Q) i)) := by
  have er : ((Marks.after c h (some (view c)) Q : ℤ) : ℂ) =
      χ (∑ i, r c (word Q.val i)) := rfl
  have es : (∑ i, r c (word Q.val i)) =
      (∑ w : (window c).Forced, r c (rowMap c (.inl w))) +
      ∑ i, r c (rowMap c (.inr (word (outSet c le Q) i))) :=
    split_sum (rowMap c) ((window c).fullOut (windowNodes c) h Q) (r c)
  rw [Marks.phaseOut,er,es,add,← factor,shuffle,mul_assoc,← add,
    ← Finset.sum_add_distrib,distribute]
  have ee (j : Fin (residual c h)) :
      χ (r c (rowMap c (.inr (word (outSet c le Q) j))) + beforeRow c (outKeys c le Q j)) =
        χ (fixed c) * χ (rowWeight c (word (outSet c le Q) j)) :=
    row_fee c _
  simp only [ee,Finset.prod_mul_distrib,Finset.prod_const,Finset.card_univ,Fintype.card_fin,common]
  ring

end Fourier.Staircase.Port.Tail
