import Fourier.DetourOverlap

/-!
# Uniqueness of the signed strip line

In the support of a suffix eigenvector choose a tableau maximizing
a weighted sum of signed contents. An adjacent ascent could only
receive its off-diagonal contribution from a tableau of larger score.
The diagonal coefficient alone would have the wrong sign. Thus the
suffix is strictly decreasing. This forces the strip geometry and,
with the prefix fixed, determines the extremal tableau uniquely.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv DiagramWindow YoungDiagram

variable {s : Orientation} {m n h : ℕ} {κ : Shape m} {ν : Shape n}
  {T : Tableau κ} {F : Tableau ν → ℝ}

/-- Every supported tableau begins with the specified tableau. -/
def FixedPrefix (T : Tableau κ) (F : Tableau ν → ℝ) : Prop :=
  ∀ S, F S ≠ 0 → ∀ (i : Fin n) (j : Fin m), i.val = j.val → S.box i = T.box j

/-- The character of each adjacent transposition inside the suffix. -/
def SignedSuffix (s : Orientation) (m : ℕ) (F : Tableau ν → ℝ) : Prop :=
  ∀ i j : Fin n, i.val + 1 = j.val → m ≤ i.val →
    generator ν i j *ᵥ F = s.phase • F

def Descending (s : Orientation) (m : ℕ) (S : Tableau ν) : Prop :=
  ∀ i j : Fin n, m ≤ i.val → i < j → code s (S.box j) < code s (S.box i)

private def score (s : Orientation) (S : Tableau ν) : ℤ :=
  ∑ i, -(i.val : ℤ) * code s (S.box i)

private theorem score_change (s : Orientation) (S U : Tableau ν)
    {i j : Fin n} (hij : i.val + 1 = j.val)
    (hs : ∀ k, S.box k = U.box (swap i j k)) :
    score s U - score s S = code s (S.box j) - code s (S.box i) := by
  let d := code s (S.box j) - code s (S.box i)
  have step (k : Fin n) :
      -(k.val : ℤ) * code s (U.box k) - -(k.val : ℤ) * code s (S.box k) =
        (if k = i then -(i.val : ℤ) * d else 0) + (if k = j then (j.val : ℤ) * d else 0) := by
    have hn : i ≠ j := by omega
    by_cases hi : k = i
    · subst k
      have he := hs j
      rw [swap_apply_right] at he
      rw [← he, if_pos rfl, if_neg hn]
      unfold d
      ring
    by_cases hj : k = j
    · subst k
      have he := hs i
      rw [swap_apply_left] at he
      rw [← he, if_neg hn.symm, if_pos rfl]
      unfold d
      ring
    have he := hs k
    rw [swap_apply_of_ne_of_ne hi hj] at he
    rw [he, if_neg hi, if_neg hj, sub_self, add_zero]
  unfold score
  rw [← Finset.sum_sub_distrib]
  simp only [step, Finset.sum_add_distrib, Finset.sum_ite_eq', Finset.mem_univ, ↓reduceIte]
  rw [← hij, Nat.cast_add, Nat.cast_one]
  unfold d
  ring

private theorem signed_gap (s : Orientation) (S : Tableau ν) (i j : Fin n) :
    (code s (S.box i) : ℝ) - code s (S.box j) =
      s.phase * (eigen ν S j - eigen ν S i) := by
  cases s <;> simp [code, Orientation.phase, eigen, Tableau.content]
  ring

private theorem maximal_adjacent (sig : SignedSuffix s m F) (S : Tableau ν)
    (hs : F S ≠ 0) (maximal : ∀ U, F U ≠ 0 → score s U ≤ score s S)
    (i j : Fin n) (hij : i.val + 1 = j.val) (start : m ≤ i.val) :
    code s (S.box j) < code s (S.box i) := by
  by_contra! bad
  have axial : generator ν i j S S = s.phase := by
    have row := congrFun (sig i j hij start) S
    rw [Matrix.mulVec, dotProduct, Pi.smul_apply, smul_eq_mul, Fintype.sum_eq_single S] at row
    · exact mul_right_cancel₀ hs row
    intro U ne
    by_cases hu : F U = 0
    · rw [hu, mul_zero]
    by_cases hg : generator ν i j S U = 0
    · rw [hg, zero_mul]
    have hh := score_change s S U hij (generator_support hij S U ne.symm hg)
    have hle := maximal U hu
    have eq : code s (S.box i) = code s (S.box j) := by omega
    have hn : S.content j ≠ S.content i := S.close_ne (by omega) (by omega)
    apply (hn ?_).elim
    cases s <;> simp only [code] at eq <;> unfold Tableau.content <;> omega
  have h := generator_axial hij S
  rw [axial, ← signed_gap] at h
  have le : (code s (S.box i) : ℝ) ≤ code s (S.box j) := Int.cast_le.mpr bad
  linarith

theorem descending_support (sig : SignedSuffix s m F) (nz : F ≠ 0) :
    ∃ S, F S ≠ 0 ∧ Descending s m S := by
  let D := Finset.univ.filter fun S => F S ≠ 0
  obtain ⟨U,hu⟩ := Function.ne_iff.mp nz
  have ne : D.Nonempty := ⟨U,Finset.mem_filter.mpr ⟨Finset.mem_univ _,hu⟩⟩
  obtain ⟨S,hs,hmax⟩ := Finset.exists_max_image D (score s) ne
  have hs' := (Finset.mem_filter.mp hs).2
  have adj := maximal_adjacent sig S hs'
    (fun V hv => hmax V (Finset.mem_filter.mpr ⟨Finset.mem_univ _,hv⟩))
  refine ⟨S,hs',?_⟩
  intro i j start hij
  induction j using WellFoundedLT.induction with
  | ind j ih =>
    let k : Fin n := ⟨j.val-1,by omega⟩
    have hk : k.val + 1 = j.val := by dsimp [k]; omega
    have step := adj k j hk (by omega)
    rcases (show i ≤ k by omega).eq_or_lt with eq | lt
    · exact eq.symm ▸ step
    · exact step.trans (ih k (by omega) lt)

/-- On a descending filling, comparable skew cells have decreasing
signed contents. This excludes two cells on a forbidden row or column. -/
theorem descending_valid (len : n = m+h) (S : Tableau ν)
    (same : ∀ (i : Fin n) (j : Fin m), i.val = j.val → S.box i = T.box j)
    (desc : Descending s m S) : Valid s κ.val ν.val := by
  have incl : κ.val ≤ ν.val := by
    intro c hc
    obtain ⟨j,rfl⟩ := (T.mem_iff _).mp hc
    exact (S.mem_iff _).mpr ⟨⟨j.val,by omega⟩,same _ j rfl⟩
  have anti (a b : Cell) (ha : a ∈ ν.val) (hna : a ∉ κ.val) (hb : b ∈ ν.val)
      (ab : a < b) : code s b < code s a := by
    obtain ⟨i,rfl⟩ := (S.mem_iff _).mp ha
    obtain ⟨j,rfl⟩ := (S.mem_iff _).mp hb
    apply desc i j _ (S.property _ _ ab)
    by_contra! hi
    exact hna ((T.mem_iff _).mpr ⟨⟨i.val,hi⟩,(same i _ rfl).symm⟩)
  cases s with
  | vertical =>
    refine ⟨incl, ?_⟩
    intro i j k a b c d
    rcases lt_trichotomy j k with lt | eq | gt
    · have h := anti _ _ a b c (Prod.lt_iff.mpr (Or.inr ⟨le_rfl, lt⟩))
      simp only [code] at h
      omega
    · exact eq
    · have h := anti _ _ c d a (Prod.lt_iff.mpr (Or.inr ⟨le_rfl, gt⟩))
      simp only [code] at h
      omega
  | horizontal =>
    refine ⟨incl, ?_⟩
    intro i j k a b c d
    rcases lt_trichotomy i j with lt | eq | gt
    · have h := anti _ _ a b c (Prod.lt_iff.mpr (Or.inl ⟨lt, le_rfl⟩))
      simp only [code] at h
      omega
    · exact eq
    · have h := anti _ _ c d a (Prod.lt_iff.mpr (Or.inl ⟨gt, le_rfl⟩))
      simp only [code] at h
      omega

theorem valid_of_nonzero (len : n = m+h) (pre : FixedPrefix T F)
    (sig : SignedSuffix s m F) (nz : F ≠ 0) : Valid s κ.val ν.val := by
  obtain ⟨S,hs,desc⟩ := descending_support sig nz
  exact descending_valid len S (pre S hs) desc

theorem zero_of_invalid (len : n = m+h) (pre : FixedPrefix T F)
    (sig : SignedSuffix s m F) (bad : ¬ Valid s κ.val ν.val) : F = 0 :=
  Classical.byContradiction fun nz => bad (valid_of_nonzero len pre sig nz)

/-- The prefix and decreasing suffix determine the whole tableau.
At a putative first difference each new box must appear later in
the other tableau, which would give opposite strict inequalities. -/
theorem descending_unique (S U : Tableau ν)
    (sp : ∀ (i : Fin n) (j : Fin m), i.val = j.val → S.box i = T.box j)
    (up : ∀ (i : Fin n) (j : Fin m), i.val = j.val → U.box i = T.box j)
    (ds : Descending s m S) (du : Descending s m U) : S = U := by
  apply Tableau.ext
  intro i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    by_cases start : i.val < m
    · exact (sp i ⟨i.val,start⟩ rfl).trans (up i _ rfl).symm
    have lo := not_lt.mp start
    by_contra ne
    obtain ⟨j,hj⟩ := (S.mem_iff _).mp (U.val i).property
    obtain ⟨k,hk⟩ := (U.mem_iff _).mp (S.val i).property
    change S.box j = U.box i at hj
    change U.box k = S.box i at hk
    have ltj : i < j := by
      rcases lt_trichotomy i j with lt | eq | gt
      · exact lt
      · exact (ne ((congrArg S.box eq).trans hj)).elim
      · exact (gt.ne (U.box_injective ((ih j gt).symm.trans hj))).elim
    have ltk : i < k := by
      rcases lt_trichotomy i k with lt | eq | gt
      · exact lt
      · exact (ne ((congrArg U.box eq).trans hk).symm).elim
      · exact (gt.ne (S.box_injective ((ih k gt).trans hk))).elim
    have a := ds i j lo ltj
    have b := du i k lo ltk
    rw [hj] at a
    rw [hk] at b
    exact a.not_gt b

theorem vector_signed (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ) :
    SignedSuffix s m (vector v len T) := by
  intro i j adj lo
  let a : Fin h := ⟨i.val-m,by omega⟩
  let b : Fin h := ⟨j.val-m,by omega⟩
  let A := band m n h len.ge
  have ha : A.slot a = i := Fin.ext (Nat.add_sub_of_le lo)
  have hb : A.slot b = j := Fin.ext (Nat.add_sub_of_le (by omega : m ≤ j.val))
  have e := A.generator s (eigen ν (fill v len T)) ν
    (v.separated (length_eq κ ν len)) (i := a) (j := b) (by dsimp [a,b]; omega)
  rw [ha,hb] at e
  exact e

private theorem subtract_prefix {G : Tableau ν → ℝ}
    (hf : FixedPrefix T F) (hg : FixedPrefix T G) (a : ℝ) : FixedPrefix T (F - a • G) := by
  intro S hs
  by_cases he : F S = 0
  · apply hg S
    intro hz
    simp [he,hz] at hs
  · exact hf S he

private theorem subtract_signed {G : Tableau ν → ℝ}
    (hf : SignedSuffix s m F) (hg : SignedSuffix s m G) (a : ℝ) :
    SignedSuffix s m (F - a • G) := by
  intro i j adj lo
  rw [Matrix.mulVec_sub, Matrix.mulVec_smul, hf i j adj lo, hg i j adj lo,
    smul_sub, smul_comm a s.phase]

/-- A fixed prefix supports precisely the line of the canonical vector
in the signed eigenspace. The multiplying scalar is its actual overlap. -/
theorem vector_projection (v : Valid s κ.val ν.val) (len : n = m+h)
    (T : Tableau κ) (F : Tableau ν → ℝ) (pre : FixedPrefix T F)
    (sig : SignedSuffix s m F) :
    F = (vector v len T ⬝ᵥ F) • vector v len T := by
  let V := vector v len T
  have hp : FixedPrefix T V := vector_prefix v len T
  have hg : SignedSuffix s m V := vector_signed v len T
  have norm : V ⬝ᵥ V = 1 := by
    simpa only [V, dotProduct, sq] using vector_norm v len T
  have nz : V ≠ 0 := by
    intro e
    rw [e, zero_dotProduct] at norm
    exact zero_ne_one norm
  obtain ⟨S,hs,ds⟩ := descending_support hg nz
  let c := F S / V S
  have residual : F - c • V = 0 := by
    by_contra hn
    obtain ⟨U,hu,du⟩ := descending_support (subtract_signed sig hg c) hn
    have eq := descending_unique S U (hp S hs) (subtract_prefix pre hp c U hu) ds du
    subst U
    apply hu
    rw [Pi.sub_apply, Pi.smul_apply, smul_eq_mul, show c = F S / V S from rfl,
      div_mul_cancel₀ _ hs, sub_self]
  change F = (V ⬝ᵥ F) • V
  rw [sub_eq_zero.mp residual, dotProduct_smul, norm, smul_eq_mul, mul_one]

end Fourier.Young.StripSeed
