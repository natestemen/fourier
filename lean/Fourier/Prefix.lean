import Fourier.Restriction

/-!
# Restriction to a prefix of arbitrary length

For a tableau with n+k entries, separate the first n cells from the k
following additions. The shape at the cut labels the smaller representation.
The whole path of later shapes is the copy index. On that index the prefix
subgroup acts by the identity.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Prefix
open Contents

variable {n k : ℕ}

/-- Act on the first n letters, fixing the final k positions pointwise. -/
def embed (p : GroupN n) : (k : ℕ) → GroupN (n+k)
  | 0 => p
  | k+1 => fixLast (embed p k)

theorem embed_cast (p : GroupN n) (k : ℕ) (i : Fin n) :
    embed p k (i.castAdd k) = (p i).castAdd k := by
  induction k with
  | zero => rfl
  | succ k ih =>
    change fixLast (embed p k) (i.castAdd k).castSucc = ((p i).castAdd k).castSucc
    rw [fixLast_cast, ih]

theorem embed_injective (k : ℕ) : Function.Injective (fun p : GroupN n => embed p k) := by
  intro p q he
  apply Equiv.ext
  intro i
  have h := congrArg (fun f : GroupN (n+k) => f (i.castAdd k)) he
  change embed p k _ = embed q k _ at h
  rw [embed_cast, embed_cast] at h
  exact Fin.ext (congrArg (@Fin.val (n+k)) h)

theorem embed_suffix (p : GroupN n) (i : Fin (n+k)) (hi : n ≤ i.val) : embed p k i = i := by
  induction k with
  | zero => exact (Nat.not_lt.mpr hi i.isLt).elim
  | succ k ih =>
    cases i using Fin.lastCases with
    | last => exact fixLast_last _
    | cast i => rw [embed, fixLast_cast, ih i hi]

/-- Every permutation fixing the suffix has exactly one prefix action. -/
theorem stabilizer_iff (q : GroupN (n+k)) :
    (∀ i : Fin (n+k), n ≤ i.val → q i = i) ↔ ∃! p : GroupN n, embed p k = q := by
  constructor
  · intro h
    induction k with
    | zero => exact ⟨q, rfl, fun _ he => he⟩
    | succ k ih =>
      obtain ⟨r, hr, _⟩ := stabilizer.mp (h (Fin.last (n+k)) (by simp))
      subst q
      have hr' (i : Fin (n+k)) (hi : n ≤ i.val) : r i = i := by
        have e := h i.castSucc hi
        rw [fixLast_cast] at e
        exact Fin.castSucc_inj.mp e
      obtain ⟨p,hp,_⟩ := ih r hr'
      have eq : embed p (k+1) = fixLast r := by rw [embed, hp]
      exact ⟨p, eq, fun a ha => embed_injective _ (ha.trans eq.symm)⟩
  · rintro ⟨p,rfl,_⟩
    exact embed_suffix p

/-- A saturated path from μ through k one-box extensions, ending at ν. -/
inductive Path (μ : Shape n) : (k : ℕ) → Shape (n+k) → Type where
  | nil : Path μ 0 μ
  | snoc {k : ℕ} {ρ : Shape (n+k)} {ν : Shape (n+(k+1))}
      (r : Path μ k ρ) (h : ρ.val ≤ ν.val) : Path μ (k+1) ν

variable {μ κ : Shape n} {ν : Shape (n+k)}

namespace Path

/-- Extend the prefix tableau using exactly the specified suffix. -/
def attach : {k : ℕ} → {ν : Shape (n+k)} → Path μ k ν → Tableau μ → Tableau ν
  | _, _, .nil, T => T
  | _, _, .snoc r h, T => addLast h (attach r T)

theorem attach_box (r : Path μ k ν) (T : Tableau μ) (i : Fin n) :
    (r.attach T).box (i.castAdd k) = T.box i := by
  induction r with
  | nil => rfl
  | @snoc k ρ ν r h ih =>
    change (addLast h (r.attach T)).box (i.castAdd k).castSucc = _
    rw [addLast_box, ih]

private theorem last_same {ρ : Shape k} {δ : Shape (k+1)} (h : ρ.val ≤ δ.val)
    (A B : Tableau ρ) :
    (addLast h A).box (Fin.last k) = (addLast h B).box (Fin.last k) := by
  obtain ⟨i,e⟩ := ((addLast h B).mem_iff _).mp ((addLast h A).val (Fin.last k)).property
  cases i using Fin.lastCases with
  | last => exact e.symm
  | cast i =>
    rw [addLast_box] at e
    obtain ⟨j,f⟩ := (A.mem_iff (B.box i)).mp (B.val i).property
    rw [← addLast_box h A j] at f
    exact ((Fin.castSucc_ne_last j) ((addLast h A).box_injective (f.trans e))).elim

/-- All later cell coordinates are determined by the path alone. -/
theorem suffix_box (r : Path μ k ν) (S T : Tableau μ) (i : Fin (n+k)) (hi : n ≤ i.val) :
    (r.attach S).box i = (r.attach T).box i := by
  induction r with
  | nil => exact (Nat.not_lt.mpr hi i.isLt).elim
  | @snoc k ρ δ r h ih =>
    cases i using Fin.lastCases with
    | last => exact last_same h (r.attach S) (r.attach T)
    | cast i => rw [attach, attach, addLast_box, addLast_box, ih i hi]

theorem attach_shape (r : Path μ k ν) (s : Path κ k ν) (S : Tableau μ) (T : Tableau κ)
    (he : r.attach S = s.attach T) : μ = κ := by
  apply Subtype.ext
  apply SetLike.ext
  intro c
  rw [S.mem_iff, T.mem_iff]
  apply exists_congr
  intro i
  rw [← r.attach_box S i, ← s.attach_box T i, he]

theorem attach_eq (r s : Path μ k ν) (S T : Tableau μ)
    (he : r.attach S = s.attach T) : r = s ∧ S = T := by
  induction r with
  | nil =>
    cases s
    exact ⟨rfl,he⟩
  | @snoc k ρ ν r h ih =>
    cases s with
    | @snoc _ τ _ s g =>
      have e : ρ = τ := by
        by_contra ne
        exact addLast_ne h g ne _ _ he
      subst τ
      obtain ⟨rfl,rfl⟩ := ih s (addLast_injective h he)
      exact ⟨rfl,rfl⟩

private theorem finite_paths (μ : Shape n) (k : ℕ) (ν : Shape (n+k)) : Finite (Path μ k ν) := by
  induction k with
  | zero =>
    haveI : Subsingleton (Path μ 0 ν) := ⟨by intro r s; cases r; cases s; rfl⟩
    exact Finite.of_subsingleton
  | succ k ih =>
    let P := Σ ρ : Shape (n+k), {_r : Path μ k ρ // ρ.val ≤ ν.val}
    letI (ρ : Shape (n+k)) : Fintype (Path μ k ρ) := by
      letI := ih ρ
      exact Fintype.ofFinite _
    let f : P → Path μ (k+1) ν := fun a => a.2.val.snoc a.2.property
    apply Finite.of_surjective f
    intro r
    cases r with
    | snoc s h => exact ⟨⟨_,s,h⟩, rfl⟩

instance (μ : Shape n) (k : ℕ) (ν : Shape (n+k)) : Fintype (Path μ k ν) :=
  letI := finite_paths μ k ν
  Fintype.ofFinite _

end Path

/-- The basis grouped by cut shape, suffix path and prefix tableau. -/
abbrev Grouped (n k : ℕ) (ν : Shape (n+k)) :=
  Σ μ : Shape n, Path μ k ν × Tableau μ

def join (a : Grouped n k ν) : Tableau ν := a.2.1.attach a.2.2

/-- The tableau decomposition retains all spectator copies. -/
def basis (n k : ℕ) (ν : Shape (n+k)) : Grouped n k ν ≃ Tableau ν := by
  apply Equiv.ofBijective join
  constructor
  · rintro ⟨μ,r,S⟩ ⟨κ,s,T⟩ he
    have e := Path.attach_shape r s S T he
    subst κ
    obtain ⟨rfl,rfl⟩ := Path.attach_eq r s S T he
    rfl
  · intro U
    induction k with
    | zero => exact ⟨⟨ν,.nil,U⟩,rfl⟩
    | succ k ih =>
      obtain ⟨⟨ρ,T,h⟩,rfl⟩ := (branchEquiv ν).surjective U
      obtain ⟨⟨μ,r,S⟩,he⟩ := ih ρ T
      exact ⟨⟨μ,r.snoc h,S⟩, congrArg (addLast h) he⟩

theorem basis_apply (r : Path μ k ν) (T : Tableau μ) :
    basis n k ν ⟨μ,r,T⟩ = r.attach T := rfl

/-- Each copy carries the same prefix representation. -/
theorem same (r : Path μ k ν) (S T : Tableau μ) (p : GroupN n) :
    (representation (n+k)).rep ν (embed p k) (r.attach S) (r.attach T) =
      (representation n).rep μ p S T := by
  induction r with
  | nil => rfl
  | @snoc k ρ ν r h ih =>
    exact (restriction_same h (r.attach S) (r.attach T) (embed p k)).trans ih

/-- Different cut shapes never mix. -/
theorem other_shape (r : Path μ k ν) (s : Path κ k ν) (hne : μ ≠ κ)
    (S : Tableau μ) (T : Tableau κ) (p : GroupN n) :
    (representation (n+k)).rep ν (embed p k) (r.attach S) (s.attach T) = 0 := by
  induction r with
  | nil => cases s; exact (hne rfl).elim
  | @snoc k ρ ν r h ih =>
    cases s with
    | @snoc _ τ _ s g =>
      rw [embed, Path.attach, Path.attach]
      by_cases e : ρ = τ
      · subst τ
        exact (restriction_same h (r.attach S) (s.attach T) (embed p k)).trans (ih s)
      · exact restriction_other h g e _ _ _

/-- Suffixes of the same shape remain orthogonal even when their paths
diverge and meet again several times after the cut. -/
theorem other_path (r s : Path μ k ν) (hne : r ≠ s)
    (S T : Tableau μ) (p : GroupN n) :
    (representation (n+k)).rep ν (embed p k) (r.attach S) (s.attach T) = 0 := by
  induction r with
  | nil => cases s; exact (hne rfl).elim
  | @snoc k ρ ν r h ih =>
    cases s with
    | @snoc _ τ _ s g =>
      rw [embed, Path.attach, Path.attach]
      by_cases e : ρ = τ
      · subst τ
        refine (restriction_same h (r.attach S) (s.attach T) (embed p k)).trans ?_
        exact ih s (fun a => hne (congrArg (fun t => Path.snoc t h) a))
      · exact restriction_other h g e _ _ _

/-- Matrix form of the spectator identity in the grouped basis. -/
theorem block (r s : Path μ k ν) (S T : Tableau μ) (p : GroupN n) :
    (representation (n+k)).rep ν (embed p k)
      (basis n k ν ⟨μ,r,S⟩) (basis n k ν ⟨μ,s,T⟩) =
      if r = s then (representation n).rep μ p S T else 0 := by
  rw [basis_apply, basis_apply]
  by_cases h : r = s
  · subst s; rw [if_pos rfl, same]
  · rw [if_neg h, other_path r s h]

/-- Counting the grouped basis gives the exact multiplicities. -/
theorem count (n k : ℕ) (ν : Shape (n+k)) :
    Fintype.card (Tableau ν) =
      ∑ μ : Shape n, Fintype.card (Path μ k ν) * Fintype.card (Tableau μ) := by
  rw [← Fintype.card_congr (basis n k ν)]
  simp [Grouped, Fintype.card_sigma, Fintype.card_prod]

/-- A complete row on arbitrary complex amplitudes. No restriction is
placed on the support of the input, including across different copies. -/
theorem amplitude (x : Tableau ν → ℂ) (r : Path μ k ν) (S : Tableau μ) (p : GroupN n) :
    (∑ U : Tableau ν,
      ((representation (n+k)).rep ν (embed p k) (r.attach S) U : ℂ) * x U) =
      ∑ T : Tableau μ, ((representation n).rep μ p S T : ℂ) * x (r.attach T) := by
  rw [← Equiv.sum_comp (basis n k ν), Fintype.sum_sigma]
  rw [Fintype.sum_eq_single μ]
  · rw [Fintype.sum_prod_type, Fintype.sum_eq_single r]
    · simp only [basis_apply, same]
    · intro s h
      simp only [basis_apply, other_path r s h.symm, Complex.ofReal_zero, zero_mul,
        Finset.sum_const_zero]
  · intro κ h
    rw [Fintype.sum_prod_type]
    simp only [basis_apply, other_shape r _ h.symm, Complex.ofReal_zero, zero_mul,
      Finset.sum_const_zero]

end Fourier.Young.Prefix
