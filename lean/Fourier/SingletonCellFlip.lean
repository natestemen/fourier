import Fourier.SingletonChunks
import Fourier.RibbonMatrix

/-!
# Reflection symmetry of the individual unit-capacity crossing

On the unmatched face the two strip vectors have lengths zero or one.
Their overlap is unchanged by reversing the exchange and interchanging the
middle shapes. On the matched face both middle shapes are the valley.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry DiagramWindow Contents Strip Young Young.StripSeed Young.SignedInduction
open Young.PieriDetour Triangular DiagramWindow.Ribbon

variable {m r l N h k : ℕ} {s d e : Orientation} {K : Shape m} {B : Shape N}

theorem small_valid (s : Orientation) {A B : YoungDiagram} (le : A ≤ B)
    (small : B.card ≤ A.card+1) : Valid s A B := by
  have bound : (B.cells \ A.cells).card ≤ 1 := by
    rw [Finset.card_sdiff_of_subset le]
    change B.card - A.card ≤ 1
    omega
  have one {x y : Contents.Cell} (hx : x ∈ B) (fx : x ∉ A) (hy : y ∈ B) (fy : y ∉ A) :
      x = y := Finset.card_le_one.mp bound _ (Finset.mem_sdiff.mpr ⟨hx,fx⟩)
        _ (Finset.mem_sdiff.mpr ⟨hy,fy⟩)
  cases s with
  | vertical => exact ⟨le,fun _ _ _ h f k e => congrArg Prod.snd (one h f k e)⟩
  | horizontal => exact ⟨le,fun _ _ _ h f k e => congrArg Prod.fst (one h f k e)⟩

theorem small_vector (v : Valid d K.val B.val) (a : N = m+h) (hh : h ≤ 1)
    (V : Tableau K) (Y : Tableau B) : vector v a V Y = if Extends V Y then 1 else 0 := by
  split
  next pre =>
    obtain ⟨τ,legal,he⟩ := ordered_surjective v a V Y pre
    rw [← he,ordered_coeff v a V τ legal]
    rcases show h = 0 ∨ h = 1 by omega with rfl|rfl <;>
      rw [show τ = 1 from Subsingleton.elim _ _] <;>
      cases d <;> simp [Orientation.coeff,H,Triangular.V,root,factor]
  next no => exact of_not_not fun nz => no (vector_prefix v a V Y nz)

private theorem resign {d' e' : Orientation} (a : r = m+h) (b : N = r+k)
    (hh : h ≤ 1) (hk : k ≤ 1) (V : Tableau K) (R : Mid d e K B r)
    (p : Valid d' K.val R.val.val) (q : Valid e' R.val.val B.val) :
    state a b V R = state a b V (⟨R.val,p,q⟩ : Mid d' e' K B r) := by
  ext Y
  unfold state
  apply Finset.sum_congr rfl
  intro W _
  rw [small_vector _ b hk,small_vector _ a hh,small_vector _ b hk,small_vector _ a hh]


private def swapAt (a : N = m+k+h) : GroupN N := Stream.recast a.symm (exchange m h k)

private theorem swap_val (a : N = m+k+h) (i : Fin N) :
    (swapAt a i).val = if i.val < m then i.val else
      if i.val < m+h then i.val+k else i.val-h := by
  subst N
  change (exchange m h k i).val = _
  split
  next lo => rw [exchange_prefix _ _ _ _ lo]
  next lo =>
    split
    next hi => exact exchange_left _ _ _ _ (by omega) hi
    next hi => exact exchange_right _ _ _ _ (by omega)

private theorem reverse_swap (a : N = m+k+h) (b : N = m+h+k) :
    swapAt b = (swapAt a)⁻¹ := by
  apply Equiv.ext
  intro i
  apply (swapAt a).injective
  change swapAt a (swapAt b i) = swapAt a ((swapAt a).symm i)
  rw [Equiv.apply_symm_apply]
  apply Fin.ext
  rw [swap_val,swap_val]
  split_ifs <;> omega

private theorem scaled_overlap (a : r = m+h) (b : l = m+k) (c : N = r+k) (f : N = l+h)
    (V : Tableau K) (R : Mid (dualSign s) s K B r) (S : Mid s (dualSign s) K B l) :
    ((state b f V S ⬝ᵥ ((representation _).rep B (swapAt (show N = m+k+h by omega)) *ᵥ
      state a c V R) : ℝ) : ℂ) = scaled s h K.val R.val.val S.val.val B.val := by
  subst r l
  obtain rfl := f
  exact overlap (h := h) (k := k) (s := s) (B := B) V R S

private theorem ratio {A D X Y : YoungDiagram}
    (ax : A ≤ X) (ay : A ≤ Y) (xd : X ≤ D) (yd : Y ≤ D)
    (len : X.card+Y.card = A.card+D.card) :
    normalization A Y / normalization X D = normalization A X / normalization Y D := by
  have hx : A.card ≤ X.card := Finset.card_le_card ax
  have hy : A.card ≤ Y.card := Finset.card_le_card ay
  have comb : D.card.choose X.card * X.card.choose A.card =
      D.card.choose Y.card * Y.card.choose A.card := by
    rw [Nat.choose_mul hx,Nat.choose_mul hy,
      ← Nat.choose_symm (show X.card-A.card ≤ D.card-A.card by omega),
      show D.card-A.card-(X.card-A.card) = Y.card-A.card by omega]
  have cx : 0 < (dimension X : ℝ) := by
    exact_mod_cast (show 0 < dimension X from tableau_card_pos (⟨X,rfl⟩ : Shape X.card))
  have cy : 0 < (dimension Y : ℝ) := by
    exact_mod_cast (show 0 < dimension Y from tableau_card_pos (⟨Y,rfl⟩ : Shape Y.card))
  rw [div_eq_div_iff (normalization_pos xd).ne' (normalization_pos yd).ne']
  unfold normalization
  rw [← Real.sqrt_mul (by positivity),← Real.sqrt_mul (by positivity)]
  congr 1
  rw [div_mul_div_comm,div_mul_div_comm]
  have lift : (D.card.choose X.card : ℝ) * X.card.choose A.card =
      (D.card.choose Y.card : ℝ) * Y.card.choose A.card := by exact_mod_cast comb
  rw [show (Y.card.choose A.card : ℝ)*dimension A*(D.card.choose Y.card*dimension Y) =
      D.card.choose Y.card*(Y.card.choose A.card : ℝ)*dimension A*dimension Y by ring,
      show (X.card.choose A.card : ℝ)*dimension A*(D.card.choose X.card*dimension X) =
      D.card.choose X.card*(X.card.choose A.card : ℝ)*dimension A*dimension X by ring, lift,
      mul_comm (dimension Y : ℝ),mul_comm (dimension X : ℝ),
      mul_div_mul_right _ _ cy.ne',mul_div_mul_right _ _ cx.ne']


private theorem plain_flip (a : r = m+h) (b : l = m+k) (c : N = r+k) (f : N = l+h)
    (hh : h ≤ 1) (hk : k ≤ 1)
    (R : Mid (dualSign s) s K B r) (S : Mid s (dualSign s) K B l) :
    OpenCell.coefficient s h K.val R.val.val S.val.val B.val =
    OpenCell.coefficient s k K.val S.val.val R.val.val B.val := by
  obtain ⟨V⟩ := Fintype.card_pos_iff.mp (tableau_card_pos K)
  have sl := S.property.1.le
  have su := S.property.2.le
  have rl := R.property.1.le
  have ru := R.property.2.le
  have a' := small_valid s rl (by rw [R.val.property,K.property];omega)
  have b' := small_valid (dualSign s) sl (by rw [S.val.property,K.property];omega)
  have c' := small_valid (dualSign s) ru (by rw [R.val.property,B.property];omega)
  have f' := small_valid s su (by rw [S.val.property,B.property];omega)
  have scale := ratio rl sl ru su (by
    rw [R.val.property,S.val.property,K.property,B.property];omega)
  have nz := (Complex.ofReal_ne_zero.mpr
    (div_pos (normalization_pos sl) (normalization_pos ru)).ne')
  apply mul_left_cancel₀ nz
  have lhs := scaled_overlap a b c f V R S
  have rhs := scaled_overlap (s := s) b a f c V ⟨S.val,b',f'⟩ ⟨R.val,a',c'⟩
  unfold Ribbon.scaled at lhs rhs
  dsimp only at rhs
  rw [← scale] at rhs
  rw [← lhs,← rhs,← resign a c hh hk V R a' c',← resign b f hk hh V S b' f',
    reverse_swap (show N = m+k+h by omega) (show N = m+h+k by omega),
    (representation _).inv,Matrix.mulVec_transpose,Matrix.dotProduct_mulVec,dotProduct_comm]

/-- The exact local coefficient, including the sign, is invariant under
reflection of a unit grid. The common bit is the pending match at this cell. -/
theorem cell_flip {A R S D : YoungDiagram} {t : ℕ}
    (kr : Valid (dualSign s) A R) (ks : Valid s A S)
    (rb : Valid s R D) (sb : Valid (dualSign s) S D)
    (hh : h ≤ 1) (hk : k ≤ 1)
    (a : R.card+t = A.card+h) (b : S.card+t = A.card+k)
    (c : D.card = R.card+k) (f : D.card = S.card+h) :
    OpenCell.coefficient s h A R S D = OpenCell.coefficient s k A S R D := by
  by_cases z : t = 0
  · subst t
    exact plain_flip (s := s) (K := ⟨A,rfl⟩) (B := ⟨D,rfl⟩)
      (r := R.card) (l := S.card) a b c f hh hk ⟨⟨R,rfl⟩,kr,rb⟩ ⟨⟨S,rfl⟩,ks,sb⟩
  · have hr : A.card ≤ R.card := Finset.card_le_card kr.le
    have hs : A.card ≤ S.card := Finset.card_le_card ks.le
    have ea : A = R := YoungDiagram.ext
      (Finset.eq_of_subset_of_card_le kr.le (show R.card ≤ A.card by omega))
    have eb : A = S := YoungDiagram.ext
      (Finset.eq_of_subset_of_card_le ks.le (show S.card ≤ A.card by omega))
    rw [← ea,← eb,show h = k by omega]

end Fourier.RectangleSchedule.UnitGrid
