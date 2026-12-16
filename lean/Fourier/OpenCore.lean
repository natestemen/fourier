import Fourier.OpenRelay
import Fourier.OpenEntry

/-!
# Separating the old column from the row and column shuffles

At a single active column, an ordinary inverse suffix on the unmatched
part is followed by a signed shuffle on positions. The inverse suffix
has no dependence on the matching table or on the row placements. The
right multiplicity vector is arbitrary, so these identities compose.
-/

noncomputable section
open scoped Classical ComplexConjugate

namespace Fourier.Young.Cut
open Contents

variable {n m k N d l : ℕ}

theorem reverseAt_sum {ι : Type} [Fintype ι] (e : n = m+k)
    (c : ι → ℂ) (f : ι → Label n → ℂ) :
    reverseAt e (∑ i, c i • f i) = ∑ i, c i • reverseAt e (f i) := by
  apply Function.LeftInverse.injective (show Function.LeftInverse (reverseAt e)
    (sweepAt e) from undoAt e)
  funext t
  rw [redoAt,sweepAt_sum]
  simp only [redoAt,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]

def chainJoin (em : n = m+k) (ed : d = k+l) :
    Mask n l × Mask m k ≃ Mask m d :=
  (Equiv.prodCongr (Equiv.cast (congrArg (fun x => Mask x l) em)) (Equiv.refl _)).trans
    (spliceAt m ed)

theorem reverseAt_join (em : n = m+k) (ed : d = k+l) (goal : N = m+d) (second : N = n+l)
    (z : Label N → ℂ) (a : Mask n l) (b : Mask m k) :
    reverseAt goal z (chainJoin em ed (a,b)) = reverseAt em (reverseAt second z a) b := by
  subst n
  let f := reverseAt goal z
  have e : consume ed f = reverseAt second z := by
    apply Function.LeftInverse.injective (show Function.LeftInverse (reverseAt second)
      (sweepAt second) from undoAt second)
    funext t
    rw [consume_suffix ed goal second,redoAt]
    rw [redoAt]
  rw [← e]
  exact (congrFun (reverse_suffix (fun v => f (spliceAt m ed (a,v)))) b).symm

end Fourier.Young.Cut

namespace Fourier.RectangleSchedule.Geometry
open Young Contents Strip DiagramWindow Young.StripSeed Edge
variable {n m k i j q r : ℕ} {g : Geometry}

def pairedAt (A : Shape m) (z : Root) (w : Tableau A → ℂ) (l : Label m) : ℂ :=
  if e : l.1 = A then
    z m ⟨A,e ▸ l.2.1⟩ * w (e ▸ l.2.2)
  else 0


abbrev paired (K : YoungDiagram) := pairedAt (⟨K,rfl⟩ : Shape K.card)

theorem paired_apply {A : Shape m} (z : Root) (w : Tableau A → ℂ) (P Q : Tableau A) :
    pairedAt A z w ⟨A,P,Q⟩ = z m ⟨A,P⟩ * w Q := by simp [pairedAt]

private theorem confined {A : Shape n} (f : Label n → ℂ)
    (total : (∑ l, conj (f l) * f l) =
      ∑ P : Tableau A, ∑ Q : Tableau A, conj (f ⟨A,P,Q⟩) * f ⟨A,P,Q⟩)
    (l : Label n) (ne : l.1 ≠ A) : f l = 0 := by
  let loss (t : Label n) := if t.1 = A then 0 else Complex.normSq (f t)
  have eq (t : Label n) : (loss t : ℂ) =
      conj (f t) * f t - (if t.1 = A then conj (f t) * f t else 0) := by
    unfold loss
    split
    · simp
    · rw [sub_zero,mul_comm,Complex.mul_conj]
  have zero : ∑ t, loss t = 0 := by
    apply Complex.ofReal_injective
    rw [Complex.ofReal_sum,Complex.ofReal_zero]
    simp_rw [eq]
    rw [Finset.sum_sub_distrib,total,Fintype.sum_sigma,Fintype.sum_eq_single A]
    · rw [Fintype.sum_prod_type]
      simp
    · intro B hB
      simp [hB]
  have nn (t) : 0 ≤ loss t := by
    unfold loss
    split
    · rfl
    · exact Complex.normSq_nonneg _
  have le := Finset.single_le_sum (f := loss) (fun t _ => nn t) (Finset.mem_univ l)
  rw [zero,show loss l = _ from if_neg ne] at le
  exact Complex.normSq_eq_zero.mp (le_antisymm le (Complex.normSq_nonneg _))

namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q) (z : Root)

def oldOut (Q : Tableau (x.oldShape 0)) :=
  Young.Cut.sweepAt (x.widthOld_eq hj)
    ((x.liftRoot hj z).prepare (x.widthOld_eq hj) (g.sign (col j)) Q)

theorem oldOut_at (Q : Tableau (x.oldShape 0)) (Y Z : Tableau x.liveShape) :
    x.oldOut hj z Q ⟨_,Y,Z⟩ =
      (vector (κ := x.oldShape 0) (ν := x.liveShape) (s := g.sign (col j))
        (x.liveLink hj).1 (x.widthOld_eq hj) Q Z : ℂ) * z x.live.card ⟨_,Y⟩ := by
  have h : Valid (g.sign (col j)) (x.oldShape 0).val x.liveShape.val := (x.liveLink hj).1
  rw [oldOut,ColumnInput.sweep,lift_eval,Young.Cut.rightAt,dif_pos h]

theorem oldOut_off (Q : Tableau (x.oldShape 0)) (l : Label x.live.card)
    (ne : l.1 ≠ x.liveShape) : x.oldOut hj z Q l = 0 := by
  refine confined _ ?_ l ne
  unfold oldOut
  rw [Young.Cut.sweepAt_norm,ColumnInput.prepare_mass _ (x.lift_loaded hj z).1,
    (x.lift_loaded hj z).2]
  refine Finset.sum_congr rfl fun Y _ => ?_
  have h := Young.Cut.rightAt_mass (R := x.oldShape 0) (B := x.liveShape)
    (s := g.sign (col j)) (x.widthOld_eq hj) (x.liveLink hj).1 Q
  conv_lhs => rw [← one_mul (_ * _),← h,Finset.sum_mul]
  exact Finset.sum_congr rfl fun Z _ => by rw [ColumnInput.sweep,map_mul];ring


def advanceOld (w : Tableau (x.oldShape 0) → ℂ) : Tableau x.liveShape → ℂ :=
  ColumnInput.extend (d := g.sign (col j)) (x.widthOld_eq hj) (x.liveLink hj).1 w

theorem reverse_old (w : Tableau (x.oldShape 0) → ℂ) :
    Young.Cut.reverseAt (x.widthOld_eq hj) (pairedAt x.liveShape z (x.advanceOld hj w)) =
      ∑ Q, w Q • (x.liftRoot hj z).prepare (x.widthOld_eq hj) (g.sign (col j)) Q := by
  apply Function.LeftInverse.injective (show Function.LeftInverse
    (Young.Cut.reverseAt (x.widthOld_eq hj)) (Young.Cut.sweepAt (x.widthOld_eq hj))
    from Young.Cut.undoAt _)
  funext l
  rw [Young.Cut.redoAt,Young.Cut.sweepAt_sum]
  change _ = ∑ Q, w Q * x.oldOut hj z Q l
  obtain ⟨B,Y,Z⟩ := l
  by_cases he : B = x.liveShape
  · subst B
    rw [paired_apply,advanceOld,ColumnInput.extend,Finset.mul_sum]
    exact Finset.sum_congr rfl fun _ _ => by rw [oldOut_at];ring
  · rw [pairedAt,dif_neg he]
    exact (Finset.sum_eq_zero fun Q _ => mul_eq_zero_of_right _ (x.oldOut_off hj z Q _ he)).symm

theorem reverse_old_apply (w : Tableau (x.oldShape 0) → ℂ)
    (a : Young.Cut.Mask (x.old 0).card x.widthOld) (P Q : Tableau (x.oldShape 0)) :
    Young.Cut.reverseAt (x.widthOld_eq hj) (pairedAt x.liveShape z (x.advanceOld hj w))
      a ⟨_,P,Q⟩ = x.innerMask hj z P a * w Q := by
  rw [reverse_old]
  simp only [innerMask,Law.mask,ColumnInput.test,ColumnInput.prepare,Finset.sum_apply,
    Pi.smul_apply,smul_eq_mul,Young.Cut.signedInput,Young.Cut.atRight,↓reduceDIte]
  rw [Fintype.sum_eq_single Q]
  · simp only [↓reduceIte,mul_comm (w Q)]
  · intro t ht
    simp [Ne.symm ht]

theorem split_pair (w : Tableau (x.oldShape 0) → ℂ)
    (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    pairedAt (x.oldShape 0) (fun n P => x.assignAt s hj z ⟨n,P⟩ b) w =
      ∑ a, x.shuffle s hj a b • Young.Cut.reverseAt (x.widthOld_eq hj)
        (pairedAt x.liveShape z (x.advanceOld hj w)) a := by
  funext l
  obtain ⟨B,P,Q⟩ := l
  by_cases he : B = x.oldShape 0
  · subst B
    simp only [paired_apply,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,reverse_old_apply,
      assign_split,Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by ring
  · rw [reverse_old]
    simp [pairedAt,he,Finset.sum_apply,ColumnInput.prepare,
      Young.Cut.signedInput,Young.Cut.atRight]

end ColumnStart


end Fourier.RectangleSchedule.Geometry
