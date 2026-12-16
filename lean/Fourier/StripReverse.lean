import Fourier.MaskPositions

/-!
# Reversing a signed strip with a fixed right prefix

The inverse singleton network takes an arbitrary left vector and one
canonical right strip to signed assignments at the original right
tableau. The proof checks both the orbit character and the prefix
support, so a subsequent column can use these assignments coherently.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut
open Contents Strip StripSeed Prefix

variable {m k : ℕ} {A : Shape m} {B : Shape (m+k)} {s : Orientation}
  (v : Valid s A.val B.val) (Q : Tableau A) (w : Tableau B → ℂ)

def stripOutput (l : Label (m+k)) : ℂ :=
  if e : l.1 = B then w (e ▸ l.2.1) * (vector v rfl Q (e ▸ l.2.2) : ℂ) else 0

theorem reverse_character (a : Mask m k) (p : GroupN k) (l : Label m) :
    reverse m k (stripOutput v Q w) (rename ((tailBand m k).embed p) a) l =
      (s.character p : ℂ) * reverse m k (stripOutput v Q w) a l := by
  have hh : right ((tailBand m k).embed p) (stripOutput v Q w) =
      (s.character p : ℂ) • stripOutput v Q w :=
    (tailBand m k).prepared_right s (eigen B (fill v rfl Q)) (v.separated _) w p
  exact congrFun (character (tail_fixed p) hh a) l

theorem stripOutput_mass :
    ∑ l, conj (stripOutput v Q w l) * stripOutput v Q w l =
      ∑ Y, conj (w Y) * w Y := by
  rw [Fintype.sum_sigma,Fintype.sum_eq_single B,Fintype.sum_prod_type]
  · refine Finset.sum_congr rfl fun Y _ => ?_
    have h : ∑ Z, ((vector v rfl Q Z : ℂ)^2) = 1 := by
      simp only [← Complex.ofReal_pow,← Complex.ofReal_sum,vector_norm,Complex.ofReal_one]
    conv_rhs => rw [← mul_one (conj (w Y) * w Y),← h,Finset.mul_sum]
    refine Finset.sum_congr rfl fun Z _ => ?_
    simp [stripOutput]
    ring
  · intro D hD
    simp [stripOutput,hD]

private theorem prefix_forced {D : Shape m} (a : Path D k B) (T : Tableau D)
    (h : vector v rfl Q (a.attach T) ≠ 0) :
    (⟨D,T⟩ : Σ K : Shape m, Tableau K) = ⟨A,Q⟩ := by
  let he := Nat.le_add_right m k
  exact (SignedInduction.take_eq _ he T (attach_extends a T)).symm.trans
    (SignedInduction.take_eq _ he Q (vector_prefix v rfl Q _ h))

theorem reverse_support (b : Mask m k) (l : Label m)
    (off : ∀ P : Tableau A, l ≠ ⟨A,P,Q⟩) :
    reverse m k (stripOutput v Q w) b l = 0 := by
  let f : Space m k := Pi.single b (Pi.single l 1)
  have zero (Y Z : Tableau B) :
      conj (suffix m k f ⟨B,Y,Z⟩) * stripOutput v Q w ⟨B,Y,Z⟩ = 0 := by
    obtain ⟨⟨D,a,T⟩,rfl⟩ := (basis m k B).surjective Z
    rw [basis_apply]
    by_cases h : vector v rfl Q (a.attach T) = 0
    · simp [stripOutput,h]
    have e := prefix_forced v Q a T h
    cases e
    have z (u : Mask m k) (P : Tableau A) : f u ⟨A,P,Q⟩ = 0 := by
      by_cases hu : u = b
      · simp [hu,f,(off P).symm]
      · simp [hu,f]
    simp [suffix_kernel,z]
  have h := suffix_parseval f (reverse m k (stripOutput v Q w))
  rw [suffix_reverse,Fintype.sum_sigma,Fintype.sum_eq_single B] at h
  · rw [Fintype.sum_prod_type] at h
    have hf (a : Mask m k) (t : Label m) :
        f a t = if a = b then if t = l then 1 else 0 else 0 := by
      by_cases e : a = b
      · simp [f,e,Pi.single_apply]
      · simp [f,e]
    simpa [zero,hf,apply_ite (conj : ℂ → ℂ),ite_mul,Finset.sum_ite_irrel] using h.symm
  · intro D hD
    simp [stripOutput,hD]

def loadStrip : DiagramWindow.ColumnInput A (m+k) where
  Index := Positions m k
  finite := inferInstance
  start := Nat.le_add_right _ _
  perm u := base (representative u)
  sorted _ := base_old_increasing _
  amp u P := (Real.sqrt (k.factorial : ℝ) : ℂ) *
    reverse m k (stripOutput v Q w) (representative u) ⟨A,P,Q⟩

theorem load_separated : (loadStrip v Q w).Separated := by
  intro i j h
  change Positions m k at i j
  apply Subtype.ext
  rw [← rep_slot i,← rep_slot j]
  funext a
  exact h (a.castAdd k) a.isLt

theorem load_prepare :
    (loadStrip v Q w).prepare rfl s Q = reverse m k (stripOutput v Q w) := by
  have read (u : Positions m k) : readMask rfl (base (representative u)) = representative u :=
    base_injective (base_readMask rfl _ (base_old_increasing _))
  funext b l
  change (∑ u : Positions m k, signedInput s (readMask rfl (base (representative u)))
    (atRight Q ((loadStrip v Q w).amp u))) b l = _
  simp only [read,Finset.sum_apply,signedInput]
  by_cases he : ∃ P : Tableau A, l = ⟨A,P,Q⟩
  · obtain ⟨P,rfl⟩ := he
    simp only [atRight,↓reduceDIte,↓reduceIte]
    exact assignment_reconstruct s (fun a => reverse m k (stripOutput v Q w) a ⟨A,P,Q⟩)
      (fun p a => reverse_character v Q w a p _) b
  · rw [reverse_support v Q w b l (not_exists.mp he)]
    refine Finset.sum_eq_zero fun u _ => mul_eq_zero_of_right _ ?_
    obtain ⟨D,P,T⟩ := l
    by_cases hd : D = A
    · subst D
      have ne : T ≠ Q := by rintro rfl; exact he ⟨P,rfl⟩
      simp [atRight,ne]
    · simp [atRight,hd]

theorem load_mass : (loadStrip v Q w).mass = ∑ Y, conj (w Y) * w Y := by
  have h := suffix_parseval (reverse m k (stripOutput v Q w)) (reverse m k (stripOutput v Q w))
  rw [suffix_reverse,stripOutput_mass,← load_prepare,
    DiagramWindow.ColumnInput.prepare_mass _ (load_separated v Q w)] at h
  exact h.symm

theorem load_eval (Y : Tableau B) : (loadStrip v Q w).eval s Y = w Y := by
  obtain ⟨Z,hz⟩ : ∃ Z, vector v rfl Q Z ≠ 0 := by
    by_contra! hz
    have h := vector_norm v rfl Q
    simp [hz] at h
  have h := (loadStrip v Q w).sweep rfl s Q Y Z
  rw [load_prepare] at h
  change suffix m k (reverse m k (stripOutput v Q w)) _ = _ at h
  rw [suffix_reverse,stripOutput,dif_pos rfl,rightAt,dif_pos v] at h
  exact mul_left_cancel₀ (show (vector v rfl Q Z : ℂ) ≠ 0 by exact_mod_cast hz)
    (h.symm.trans (mul_comm _ _))

/-- The opening can be chosen independently of the eventual right index. -/
theorem load_exists {N : ℕ} {D : Shape N} (start : m ≤ N)
    (good : Valid s A.val D.val) (z : Tableau D → ℂ) :
    ∃ u : DiagramWindow.ColumnInput A N, u.Separated ∧
      u.mass = (∑ Y, conj (z Y) * z Y) ∧ ∀ Y, u.eval s Y = z Y := by
  obtain ⟨t,ht⟩ := Nat.exists_eq_add_of_le start
  subst N
  obtain ⟨R⟩ := tableau_nonempty A
  exact ⟨loadStrip good R z,load_separated good R z,load_mass good R z,load_eval good R z⟩

end Fourier.Young.Cut
