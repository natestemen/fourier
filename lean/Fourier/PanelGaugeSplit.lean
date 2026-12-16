import Fourier.PanelTwist

/-!
# Splitting the lexicographic sign at a strip boundary

All comparisons between the earlier and the later skew intervals
depend only on their actual cell sets. The remaining comparisons
are internal to the two words.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents Equiv YoungDiagram StripSeed Finset

variable {d m n k : ℕ} {K : Shape d} {A : Shape m} {B : Shape n}
  {W : Tableau K} {T : Tableau A} {Y : Tableau B}

def cross (D A B : YoungDiagram) : ℂ :=
  ∏ a ∈ A.cells \ D.cells, ∏ b ∈ B.cells \ A.cells, compareBox a b

theorem cross_sq (D A B : YoungDiagram) : cross D A B ^ 2 = 1 := by
  simp only [cross,← Finset.prod_pow,compare_sq,prod_const_one]

theorem cross_real (D A B : YoungDiagram) : conj (cross D A B) = cross D A B := by
  simp only [cross,map_prod]
  refine prod_congr rfl fun i _ => prod_congr rfl fun j _ => ?_
  unfold compareBox
  split <;> simp

private theorem prod_skew (pre : Extends T Y) (f : Cell → ℂ) :
    (∏ i, if m ≤ i.val then f (Y.box i) else 1) =
      ∏ a ∈ B.val.cells \ A.val.cells, f a := by
  rw [← prod_filter]
  refine prod_bij (fun i _ => Y.box i)
    (fun i h => pre.skew_mem i (mem_filter.mp h).2)
    (fun _ _ _ _ eq => Y.box_injective eq) ?_ (fun _ _ => rfl)
  intro a ha
  obtain ⟨mem,nmem⟩ := mem_sdiff.mp ha
  obtain ⟨i,rfl⟩ := (Y.mem_iff _).mp mem
  refine ⟨i,mem_filter.mpr ⟨mem_univ _,?_⟩,rfl⟩
  by_contra! lt
  exact nmem ((T.mem_iff _).mpr ⟨⟨i.val,lt⟩,(pre _ _ rfl).symm⟩)

variable {C : Shape (m+k)} {Z : Tableau C}

private theorem after (pre : Extends T Z) (f : Cell → ℂ) :
    (∏ i : Fin k, f (Z.box (i.natAdd m))) =
      ∏ a ∈ C.val.cells \ A.val.cells, f a := by
  rw [← prod_skew pre f,Fin.prod_univ_add]
  simp [Nat.not_le.mpr]

private theorem last (le : d ≤ m) (Z : Tableau C) (i : Fin k) :
    (∏ j, factor d Z (i.natAdd m) j) =
      ∏ j : Fin k, if i < j then compareBox (Z.box (i.natAdd m)) (Z.box (j.natAdd m)) else 1 := by
  rw [Fin.prod_univ_add]
  have a : (∏ j : Fin m, factor d Z (i.natAdd m) (j.castAdd k)) = 1 := by
    refine prod_eq_one fun j _ => ?_
    rw [factor,if_neg]
    simp only [Fin.lt_def,Fin.val_natAdd,Fin.val_castAdd]
    omega
  rw [a,one_mul]
  exact prod_congr rfl fun j _ => by
    simp only [factor,Fin.val_natAdd,show d ≤ m+i.val by omega,true_and,Fin.natAdd_lt_natAdd_iff]

theorem phase_after (Z : Tableau C) :
    phase m Z =
      ∏ i : Fin k, ∏ j : Fin k,
        if i < j then compareBox (Z.box (i.natAdd m)) (Z.box (j.natAdd m)) else 1 := by
  rw [phase,Fin.prod_univ_add]
  simp_rw [last le_rfl Z]
  have e : (∏ i : Fin m, ∏ j, factor m Z (i.castAdd k) j) = 1 :=
    prod_eq_one fun i _ => prod_eq_one fun j _ => by
      rw [factor,if_neg (fun h => (not_le.mpr i.isLt) h.1)]
  rw [e,one_mul]

theorem phase_split (le : d ≤ m) (old : Extends W T) (pre : Extends T Z) :
    phase d Z = phase d T * cross K.val A.val C.val * phase m Z := by
  rw [phase,Fin.prod_univ_add,phase_after]
  simp_rw [last le Z]
  congr 1
  have step (i : Fin m) :
      (∏ j, factor d Z (i.castAdd k) j) =
      (∏ j, factor d T i j) * if d ≤ i.val then
        (∏ b ∈ C.val.cells \ A.val.cells, compareBox (T.box i) b) else 1 := by
    rw [Fin.prod_univ_add]
    congr 1
    · apply prod_congr rfl
      intro j _
      simp only [factor,Fin.val_castAdd,Fin.lt_def,pre (i.castAdd k) i rfl,
        pre (j.castAdd k) j rfl]
    · rw [← after pre (compareBox (T.box i))]
      by_cases hi : d ≤ i.val
      · rw [if_pos hi]
        refine prod_congr rfl fun j _ => ?_
        rw [factor,if_pos,pre _ i rfl]
        exact ⟨hi,show i.val < m+j.val by omega⟩
      · rw [if_neg hi]
        exact prod_eq_one fun j _ => by rw [factor,if_neg (fun h => hi h.1)]
  simp_rw [step]
  rw [prod_mul_distrib,prod_skew old (fun a => ∏ b ∈ C.val.cells \ A.val.cells, compareBox a b)]
  rfl

end Fourier.Young.Cut.Panel.Gauge
