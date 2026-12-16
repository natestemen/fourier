import Fourier.PanelGaugeSplit

/-!
# Exact gauge of one transposed signed strip

A vertical strip has distinct physical rows. Their increasing order
is decreasing physical content order, while the alternating coefficient
uses increasing contents. Thus one factor of minus one per internal
pair remains after the word-dependent lexicographic sign cancels.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents Equiv YoungDiagram Strip StripSeed Finset TransposeBranch

variable {m k : ℕ} {A : Shape m} {B : Shape (m+k)}
  {T : Tableau A} {Y : Tableau B} {s : Orientation}

def word (s : Orientation) (Y : Tableau B) (i : Fin k) : ℝ :=
  code s (Y.box (i.natAdd m))

theorem actual (v : Valid s A.val B.val) (pre : Extends T Y) :
    vector v rfl T Y = s.wordCoeff (word s Y) := by
  obtain ⟨τ,l,rfl⟩ := ordered_surjective v rfl T Y pre
  have e : word s (ordered v rfl T τ l) = v.labels (length_eq A B rfl) ∘ τ := by
    funext i
    unfold word
    rw [show i.natAdd m = (band m (m+k) k le_rfl).slot i from rfl,ordered_box]
    rfl
  rw [e,ordered_coeff,s.wordCoeff_eq_coeff (v.sorted _)]

private theorem increasing_row {D E : YoungDiagram} (v : Valid .vertical D E)
    {x y : Cell} (hx : x ∈ E.cells \ D.cells) (hy : y ∈ E.cells \ D.cells)
    (lt : x.1 < y.1) : code .vertical y < code .vertical x := by
  by_cases le : x.2 ≤ y.2
  · exact v.anti hx hy (Prod.lt_iff.mpr (Or.inl ⟨lt,le⟩))
  simp only [code]
  omega

theorem pair_vertical {D E : YoungDiagram} (v : Valid .vertical D E)
    {x y : Cell} (hx : x ∈ E.cells \ D.cells) (hy : y ∈ E.cells \ D.cells)
    (ne : x ≠ y) :
    compareBox x y *
      ((Orientation.vertical.pairSign (code .vertical x) (code .vertical y) : ℝ) : ℂ) = -1 := by
  have diff : x.1 ≠ y.1 := by
    intro eq
    obtain ⟨a,b⟩ := mem_sdiff.mp hx
    obtain ⟨c,d⟩ := mem_sdiff.mp hy
    have aux : (x.1,y.2) = y := Prod.ext eq rfl
    exact ne (Prod.ext eq (v.2 x.1 x.2 y.2 a b (by rwa [aux]) (by rwa [aux])))
  rcases lt_or_gt_of_ne diff with lt|gt
  · have h := increasing_row v hx hy lt
    rw [Orientation.pairSign,if_pos (Int.cast_lt.mpr h)]
    simp [compareBox,not_lt_of_ge lt.le,diff.symm,Orientation.phase]
  · have h := increasing_row v hy hx gt
    rw [Orientation.pairSign,if_neg (not_lt.mpr (Int.cast_le.mpr h.le))]
    simp [compareBox,gt]

theorem internal (k : ℕ) :
    (∏ i : Fin k, ∏ j : Fin k, if i < j then (-1 : ℂ) else 1) = (-1 : ℂ) ^ k.choose 2 := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [Fin.prod_univ_succ]
    simp only [Fin.prod_univ_succ,lt_self_iff_false,if_false,Fin.succ_pos,if_true,
      Fin.not_lt_zero,Fin.succ_lt_succ_iff,one_mul,Finset.prod_const,card_univ,Fintype.card_fin]
    rw [ih,Nat.choose_succ_succ,Nat.choose_one_right,pow_add]

theorem word_phase (v : Valid .vertical A.val B.val) (pre : Extends T Y) :
    phase m Y * ((Orientation.vertical.wordSign (word .vertical Y) : ℝ) : ℂ) =
      (-1 : ℂ) ^ k.choose 2 := by
  rw [phase_after,Orientation.wordSign,Complex.ofReal_prod,← prod_mul_distrib,← internal k]
  refine prod_congr rfl fun i _ => ?_
  rw [Complex.ofReal_prod,← prod_mul_distrib]
  refine prod_congr rfl fun j _ => ?_
  by_cases lt : i < j
  · simp only [if_pos lt,word]
    exact pair_vertical v (pre.skew_mem _ (Nat.le_add_right _ _))
      (pre.skew_mem _ (Nat.le_add_right _ _))
      (Y.box_injective.ne ((Fin.natAdd_injective k m).ne lt.ne))
  · simp [lt]

theorem transposed_pre (pre : Extends T Y) :
    Extends (tableaux A T) (tableaux B Y) :=
  fun i j eq => congrArg Prod.swap (pre i j eq)

theorem reflects_pre (pre : Extends (tableaux A T) (tableaux B Y)) :
    Extends T Y := by
  intro i j eq
  simpa only [box_transpose,Prod.swap_swap] using congrArg Prod.swap (pre i j eq)

theorem strip (v : Valid .horizontal A.val B.val)
    (u : Valid .vertical (shape A).val (shape B).val) (T : Tableau A) (Y : Tableau B) :
    phase m (tableaux B Y) * (vector u rfl (tableaux A T) (tableaux B Y) : ℂ) =
      (-1 : ℂ) ^ k.choose 2 * (vector v rfl T Y : ℂ) := by
  by_cases pre : Extends T Y
  · have eq : word .vertical (tableaux B Y) = word .horizontal Y := rfl
    have simple (w : Fin k → ℝ) : Orientation.horizontal.wordSign w = 1 := by
      simp [Orientation.wordSign,Orientation.pairSign,Orientation.phase]
    rw [actual v pre,actual u (transposed_pre pre),Orientation.wordCoeff_eq_root,
      Orientation.wordCoeff_eq_root,simple,one_mul,Complex.ofReal_mul,← mul_assoc,
      word_phase u (transposed_pre pre),eq]
  · have a : vector v rfl T Y = 0 :=
      by_contra fun nz => pre (vector_prefix v rfl T Y nz)
    have b : vector u rfl (tableaux A T) (tableaux B Y) = 0 :=
      by_contra fun nz => pre (reflects_pre (vector_prefix u rfl _ _ nz))
    rw [a,b,Complex.ofReal_zero,mul_zero,mul_zero]

end Fourier.Young.Cut.Panel.Gauge
