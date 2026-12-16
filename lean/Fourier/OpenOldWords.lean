import Fourier.OpenRouting
import Fourier.SingletonAgreement

/-!
# Independence of the old skew coefficients from the valley tableau

Two fillings of the initial diagram have the same coefficients on
the same skew word. This permits the common endpoint contraction to
take place before choosing any old row or old column filling.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Young Contents Strip Young.StripSeed Young.SignedInduction UnitGrid DiagramWindow Edge
variable {m n k i r q : ℕ} {g : Geometry} {A : Shape m} {B : Shape n}

theorem atom_after (T U : Tableau A) (Y Z : Tableau B) (s : Orientation)
    (ht : Extends T Y) (hu : Extends U Z) (same : ∀ i : Fin n, m ≤ i.val → Y.box i = Z.box i) :
    rowAtom s T Y = rowAtom s U Z := by
  unfold rowAtom
  split
  · rename_i h
    split
    · rename_i v
      let len := (Nat.add_sub_of_le h).symm
      obtain ⟨τ,l,e⟩ := ordered_surjective v len T _ ht
      obtain ⟨σ,l',e'⟩ := ordered_surjective v len U _ hu
      have eq : τ = σ := by
        apply Equiv.ext
        intro i
        apply (v.order (length_eq A B len)).injective
        apply Subtype.ext
        rw [← ordered_box v len T τ l,← ordered_box v len U σ l',e,e']
        exact same _ (Nat.le_add_right _ _)
      subst σ
      rw [← e,← e',ordered_coeff,ordered_coeff]
    · rfl
  · rfl

private theorem pair_pre {C D : Shape k} (P : Tableau C) (Q : Tableau D)
    (Y Z : Tableau B) (le : k ≤ n) (low : m ≤ k) (eq : C.val = D.val)
    (py : Extends P Y) (qz : Extends Q Z) (same : ∀ i : Fin n, m ≤ i.val → Y.box i = Z.box i)
    {F : ℕ → YoungDiagram}
    (prev : ∀ U V : Tableau C, (∀ j : Fin k, m ≤ j.val → U.box j = V.box j) →
      g.rowWave F i U = g.rowWave F i V) :
    g.rowWave F i P * rowAtom (g.sign (row i)) P Y =
      g.rowWave F i Q * rowAtom (g.sign (row i)) Q Z := by
  have e : C = D := Subtype.ext eq
  subst D
  rw [atom_after _ _ _ _ _ py qz (fun j hj => same j (low.trans hj))]
  apply congrArg (· * _)
  apply prev
  intro j hj
  let t : Fin n := ⟨j.val,j.isLt.trans_le le⟩
  exact (py t j rfl).symm.trans ((same t hj).trans (qz t j rfl))

theorem wave_after (g : Geometry) {F : ℕ → YoungDiagram}
    (sizes : ∀ u ≤ i, m ≤ (F u).card)
    (Y Z : Tableau B) (same : ∀ t : Fin n, m ≤ t.val → Y.box t = Z.box t) :
    g.rowWave F i Y = g.rowWave F i Z := by
  induction i generalizing n with
  | zero => rw [rowWave,rowWave]
  | succ i ih =>
    rw [rowWave,rowWave]
    split
    · split
      · rename_i le
        have low := sizes i (by omega)
        have h := common_prefix Y Z le (Or.inr (fun t ht => same t (low.trans ht)))
        rw [path_at Y le,path_at Z le] at h
        exact pair_pre _ _ Y Z le low h (take_extends Y le) (take_extends Z le) same
          (fun _ _ a => ih (fun u hu => sizes u (by omega)) _ _ a)
      · rfl
    · rfl

namespace Inbound
open EndSpace
variable (x : g.OpenInput r q)

theorem row_valid (hi : i < r) :
    Valid (g.sign (row i)) (inputRows x i) (inputRows x (i+1)) := by
  have h := (g.firstSeam r q x).rows_valid hi
  rw [firstSeam,transport_shapes] at h
  exact h

theorem row_mono (hi : i ≤ r) : (chain x 0).card ≤ (inputRows x i).card := by
  induction i with
  | zero => rfl
  | succ i ih => exact (ih (by omega)).trans (size_le (row_valid x hi).le)

theorem row_top : inputRows x r = g.left := by simp [inputRows,x.start]

theorem row_card : (chain x 0).card ≤ g.left.card := by
  rw [← row_top x]
  exact row_mono x le_rfl

def rowState (V : Fill (chain x 0)) : Fill g.left → ℂ :=
  g.chainAmp (inputRows x) r (singleRoot V)

theorem row_based (V : Fill (chain x 0)) (P : Fill g.left)
    (nz : rowState x V P ≠ 0) : Extends V P :=
  UnitGrid.Slice.old_prefix P (row_card x) (right_ne_zero_of_mul nz)


theorem rowState_eq (V : Fill (chain x 0)) (P : Fill g.left) :
    rowState x V P = if Extends V P then g.rowWave (inputRows x) r P else 0 := by
  by_cases e : Extends V P
  · rw [if_pos e,rowState,chainAmp,show (EndSpace.inputRows x 0).card = (chain x 0).card from rfl,
      origin_eq _ _ (row_card x),take_eq _ _ _ e,
      singleRoot_eq,if_pos rfl,mul_one]
  · rw [if_neg e]
    exact of_not_not fun nz => e (row_based x V P nz)

end Inbound

/-- Prefixing either of two skew vectors by a common initial tableau
gives the same inner product. Different initial tableaux are orthogonal. -/
theorem skew_inner (le : m ≤ n) (F G : Tableau B → ℂ)
    (hF : ∀ Y Z, (∀ i : Fin n, m ≤ i.val → Y.box i = Z.box i) → F Y = F Z)
    (hG : ∀ Y Z, (∀ i : Fin n, m ≤ i.val → Y.box i = Z.box i) → G Y = G Z)
    (P R Q : Tableau A) :
    (∑ Y, conj (if Extends P Y then F Y else 0) * (if Extends R Y then G Y else 0)) =
      if P = R then ∑ Y, conj (if Extends Q Y then F Y else 0) *
        (if Extends Q Y then G Y else 0) else 0 := by
  obtain ⟨k,rfl⟩ := Nat.exists_eq_add_of_le le
  have inner (T U : Tableau A) :
      (∑ Y, conj (if Extends T Y then F Y else 0) * (if Extends U Y then G Y else 0)) =
        if T = U then ∑ p : Prefix.Path A k B, conj (F (p.attach Q)) * G (p.attach Q)
          else 0 := by
    rw [← Equiv.sum_comp (Prefix.basis m k B),Fintype.sum_sigma,Fintype.sum_eq_single A]
    · rw [Fintype.sum_prod_type]
      have eq (p : Prefix.Path A k B) (Y Z : Tableau A) : Extends Y (p.attach Z) ↔ Z = Y := by
        refine ⟨fun h => ?_,by rintro rfl;exact Young.Cut.attach_extends _ _⟩
        have e := (take_eq _ le _ (Young.Cut.attach_extends p Z)).symm.trans
          (take_eq _ le Y h)
        simpa using e
      have parts := Finset.sum_ite_irrel (T = U) Finset.univ
        (fun p : Prefix.Path A k B => conj (F (p.attach Q)) * G (p.attach Q)) (fun _ => 0)
      rw [Finset.sum_const_zero] at parts
      rw [← parts]
      refine Finset.sum_congr rfl fun p _ => ?_
      rw [Fintype.sum_eq_single T]
      · rw [Prefix.basis_apply,if_pos (Young.Cut.attach_extends p T),eq,hF _ _ (p.suffix_box T Q),
          hG _ _ (p.suffix_box T Q)]
        split <;> simp
      · intro Y hY
        rw [Prefix.basis_apply,if_neg ((eq _ _ _).not.mpr hY),map_zero,zero_mul]
    · intro D nd
      apply Finset.sum_eq_zero
      rintro ⟨p,Y⟩ _
      rw [Prefix.basis_apply]
      have ne : ¬ Extends T (p.attach Y) := by
        intro h
        have e := (take_eq _ le _ (Young.Cut.attach_extends p Y)).symm.trans (take_eq _ le _ h)
        exact nd (congrArg Sigma.fst e)
      rw [if_neg ne,map_zero,zero_mul]
  rw [inner P R,inner Q Q,if_pos rfl]


end Fourier.RectangleSchedule.Geometry
