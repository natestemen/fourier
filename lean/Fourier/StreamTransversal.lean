import Fourier.StreamAppend

/-!
# The increasing representative selected by a mask

A shuffle is increasing on the old arguments and on the star arguments
separately. These two order conditions and the old-image mask determine
the permutation uniquely. Starting the stream at the identity realizes
this representative even if there are stars in the initial suffix.
-/

noncomputable section
namespace Fourier.Young.SignedInduction.Stream
open Equiv

variable {n h M : ℕ}

/-- The two contiguous source blocks both retain their internal order. -/
def Increasing (m : ℕ) (g : GroupN n) : Prop :=
  ∀ i j : Fin n, i < j → (i.val < m ↔ j.val < m) → g i < g j

private theorem inverse_increasing {m : ℕ} {g : GroupN n} (inc : Increasing m g)
    (a b : Fin n) (lt : a < b) (same : (g.symm a).val < m ↔ (g.symm b).val < m) :
    g.symm a < g.symm b := by
  by_contra! ge
  rcases ge.eq_or_lt with eq | gt
  · exact lt.ne (g.symm.injective eq).symm
  · have := inc _ _ gt same.symm
    rw [apply_symm_apply,apply_symm_apply] at this
    exact lt.not_gt this

private theorem of_inverse_increasing {m : ℕ} {g : GroupN n}
    (inv : ∀ a b : Fin n, a < b → ((g.symm a).val < m ↔ (g.symm b).val < m) →
      g.symm a < g.symm b) : Increasing m g := by
  intro i j lt same
  by_contra! ge
  rcases ge.eq_or_lt with eq | gt
  · exact lt.ne (g.injective eq).symm
  · have h := inv _ _ gt (by simpa only [symm_apply_apply] using same.symm)
    rw [symm_apply_apply,symm_apply_apply] at h
    exact lt.not_gt h

variable (d : Stream n h M)

/-- Stability is preserved for any increasing starting shuffle. -/
theorem perm_increasing (p : GroupN n) (inc : Increasing (d.r 0) p)
    (t : ℕ) (ht : t ≤ h) : Increasing (d.r t) (d.perm p t ht) := by
  induction t with
  | zero => exact inc
  | succ t ih =>
    have step := d.step t ht
    have fit := d.fits (show t ≤ h by omega)
    let f := d.perm p t (show t ≤ h by omega)
    let g := d.perm p (t+1) ht
    have rank (a : Fin (n+t)) :
        (g.symm a.castSucc).val =
          if (f.symm a).val < d.r t then (f.symm a).val
          else (f.symm a).val + d.r (t+1) - d.r t :=
      d.carry p (Nat.le_succ t) ht a a.castSucc rfl
    have last : (g.symm (Fin.last (n+t))).val =
        if d.r (t+1) = d.r t then n+t else d.r t := by
      have e := d.new_rank p ht (Fin.last t)
      change (g.symm (Fin.last (n+t))).val =
        (if d.r (t+1) = d.r t then n+t+d.r (t+1)-d.r t else d.r t) at e
      rw [e]
      split <;> omega
    apply of_inverse_increasing
    intro a b lt same
    change (g.symm a).val < d.r (t+1) ↔ (g.symm b).val < d.r (t+1) at same
    change (g.symm a).val < (g.symm b).val
    cases a using Fin.lastCases with
    | last => exact (not_lt_of_ge b.le_last lt).elim
    | cast a =>
      cases b using Fin.lastCases with
      | last =>
        erw [rank,last] at same ⊢
        split_ifs at same ⊢ <;> omega
      | cast b =>
        have hab := Fin.castSucc_lt_castSucc_iff.mp lt
        rw [rank,rank] at same ⊢
        have he : (f.symm a).val < d.r t ↔ (f.symm b).val < d.r t := by
          split_ifs at same <;> omega
        have hw : f.symm a < f.symm b := inverse_increasing (ih (by omega)) a b hab he
        split_ifs <;> omega

/-- The old-image mask, for arbitrary initial permutation. -/
def oldAt (p : GroupN n) (y : ℕ) : Prop :=
  if hy : y < n then (p.symm ⟨y,hy⟩).val < d.r 0
  else d.r (y-n+1) = d.r (y-n) + 1

theorem old_iff (p : GroupN n) (t : ℕ) (ht : t ≤ h) (a : Fin (n+t)) :
    ((d.perm p t ht).symm a).val < d.r t ↔ d.oldAt p a.val := by
  unfold oldAt
  by_cases ha : a.val < n
  · let i : Fin n := ⟨a.val,ha⟩
    rw [dif_pos ha]
    have hi : i.castAdd t = a := Fin.ext rfl
    have he := d.initial_rank p t ht i
    rw [hi] at he
    rw [he]
    change _ ↔ (p.symm i).val < d.r 0
    have := d.mono (Nat.zero_le t) ht
    split <;> omega
  · rw [dif_neg ha]
    let j : Fin t := ⟨a.val-n,by omega⟩
    have he := d.new_rank p ht j
    rw [show (⟨n+j.val,by omega⟩ : Fin (n+t)) = a from Fin.ext
      (Nat.add_sub_of_le (not_lt.mp ha))] at he
    rw [he]
    change _ ↔ d.r (j.val+1) = d.r j.val + 1
    have := d.step j.val (j.isLt.trans_le ht)
    have := d.mono (show j.val+1 ≤ t from j.isLt) ht
    have := d.fits (show j.val ≤ h by omega)
    split <;> omega

/-- A representative sends the terminal block precisely to the stars
and preserves the order on each of the two source blocks. -/
def Representative (m : ℕ) (stars : Fin n → Prop) (g : GroupN n) : Prop :=
  Increasing m g ∧ ∀ i, stars (g i) ↔ m ≤ i.val

theorem representative_unique {m : ℕ} {stars : Fin n → Prop} {g f : GroupN n}
    (hg : Representative m stars g) (hf : Representative m stars f) : g = f := by
  apply Equiv.ext
  intro i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    have compare (a b : GroupN n) (ha : Representative m stars a)
        (hb : Representative m stars b) (prev : ∀ j, j < i → a j = b j) : b i ≤ a i := by
      let j := b.symm (a i)
      have eq : b j = a i := b.apply_symm_apply _
      have ge : i ≤ j := by
        by_contra! lt
        exact lt.ne (a.injective ((prev j lt).trans eq))
      rcases ge.eq_or_lt with e | lt
      · exact ((congrArg b e).trans eq).le
      have same : i.val < m ↔ j.val < m := by
        have h : m ≤ i.val ↔ m ≤ j.val :=
          (ha.2 i).symm.trans ((congrArg stars eq.symm).to_iff.trans (hb.2 j))
        omega
      exact (hb.1 i j lt same).le.trans_eq eq
    exact le_antisymm (compare f g hf hg (fun _ h => (ih _ h).symm)) (compare g f hg hf ih)

/-- The star mask of the new letters, embedded after the start. -/
def stars (y : Fin (n+h)) : Prop :=
  n ≤ y.val ∧ d.r (y.val-n+1) = d.r (y.val-n)

theorem representative (start : d.r 0 = n) :
    Representative M d.stars (d.perm 1 h le_rfl) := by
  constructor
  · have e := d.perm_increasing 1 (fun _ _ lt _ => lt) h le_rfl
    rwa [d.finish] at e
  intro i
  let y := d.perm 1 h le_rfl i
  have he : i.val < M ↔ d.oldAt 1 y.val := by
    have e := d.old_iff 1 h le_rfl y
    unfold y at *
    rw [symm_apply_apply,d.finish] at e
    exact e
  change d.stars y ↔ _
  unfold oldAt at he
  unfold stars
  by_cases hy : y.val < n
  · rw [dif_pos hy] at he
    change i.val < M ↔ y.val < d.r 0 at he
    omega
  · rw [dif_neg hy] at he
    have := d.step (y.val-n) (by omega)
    omega

/-- For the given mask this is the unique increasing transversal. -/
theorem transversal (start : d.r 0 = n) :
    ∃! g : GroupN (n+h), Representative M d.stars g :=
  ⟨d.perm 1 h le_rfl, d.representative start,
    fun _ hg => representative_unique hg (d.representative start)⟩

section Masks

/-- Old positions strictly before a given cut in a finite star mask. -/
def before (I : Finset (Fin h)) (t : ℕ) : Finset (Fin h) :=
  (Finset.univ \ I).filter fun j => j.val < t

theorem before_step (I : Finset (Fin h)) (j : Fin h) :
    (before I (j.val+1)).card = (before I j.val).card + if j ∈ I then 0 else 1 := by
  by_cases mem : j ∈ I
  · have eq : before I (j.val+1) = before I j.val := by
      ext a
      simp only [before, Finset.mem_filter, Finset.mem_sdiff, Finset.mem_univ, true_and]
      by_cases he : a = j
      · simp [he,mem]
      · have ne := mt Fin.ext he
        rw [show a.val < j.val+1 ↔ a.val < j.val by omega]
    rw [eq, if_pos mem, Nat.add_zero]
  · have eq : before I (j.val+1) = insert j (before I j.val) := by
      ext a
      simp only [before, Finset.mem_insert, Finset.mem_filter, Finset.mem_sdiff,
        Finset.mem_univ, true_and]
      by_cases he : a = j
      · simp [he,mem]
      · have ne := mt Fin.ext he
        rw [show a.val < j.val+1 ↔ a.val < j.val by omega, or_iff_right he]
    rw [eq, Finset.card_insert_of_notMem (by simp [before]), if_neg mem]

/-- Every finite subset of the new destinations gives a stream.
Its initial cut consists of n old letters and no stars. -/
def fromMask (n : ℕ) (I : Finset (Fin h)) : Stream n h (n + (h - I.card)) where
  r t := n + (before I t).card
  start := by simp [before]
  finish := by
    have he : before I h = Finset.univ \ I := by
      ext j
      simp [before]
    rw [he, Finset.card_sdiff_of_subset (Finset.subset_univ I), Finset.card_univ, Fintype.card_fin]
  step t ht := by
    have e := before_step I ⟨t,ht⟩
    simp only at e
    split at e <;> omega

@[simp] theorem fromMask_start (n : ℕ) (I : Finset (Fin h)) :
    (fromMask n I).r 0 = n := by simp [fromMask,before]

theorem fromMask_stars (n : ℕ) (I : Finset (Fin h)) (y : Fin (n+h)) :
    (fromMask n I).stars y ↔ ∃ j ∈ I, y.val = n+j.val := by
  unfold stars
  by_cases hy : n ≤ y.val
  · let j : Fin h := ⟨y.val-n,by omega⟩
    have eq : y.val = n+j.val := (Nat.add_sub_of_le hy).symm
    have step := before_step I j
    change n ≤ y.val ∧ n + (before I (j.val+1)).card = n + (before I j.val).card ↔ _
    rw [step]
    constructor
    · intro hh
      exact ⟨j,by split at hh <;> first | assumption | omega,eq⟩
    · rintro ⟨k,hk,he⟩
      have e : j = k := Fin.ext (by omega)
      rw [if_pos (e.symm ▸ hk), Nat.add_zero]
      exact ⟨hy,rfl⟩
  · exact ⟨fun f => (hy f.1).elim,fun ⟨j,_,e⟩ => by omega⟩

theorem fromMask_representative (n : ℕ) (I : Finset (Fin h)) :
    Representative (n+(h-I.card)) (fun y : Fin (n+h) => ∃ j ∈ I, y.val = n+j.val)
      ((fromMask n I).perm 1 h le_rfl) := by
  have hw := (fromMask n I).representative (fromMask_start n I)
  exact ⟨hw.1,fun i => (fromMask_stars n I _).symm.trans (hw.2 i)⟩

private theorem cast_representative {a b m l : ℕ} (he : a = b) (hl : m = l)
    (g : GroupN a) (S : Fin a → Prop) (T : Fin b → Prop)
    (hs : ∀ x, S x ↔ T (Fin.cast he x)) (rep : Representative m S g) :
    Representative l T (recast he g) := by
  subst b l
  exact ⟨rep.1,fun i => (hs _).symm.trans (rep.2 i)⟩

/-- The permutation associated to a star mask on the entire destination set. -/
def maskPermutation (I : Finset (Fin h)) : GroupN h :=
  recast (Nat.zero_add h) ((fromMask 0 I).perm 1 h le_rfl)

theorem maskPermutation_representative (I : Finset (Fin h)) :
    Representative (h-I.card) (fun y => y ∈ I) (maskPermutation I) := by
  refine cast_representative (Nat.zero_add h) (Nat.zero_add (h-I.card)) _ _ _
    ?_ (fromMask_representative 0 I)
  intro x
  constructor
  · rintro ⟨j,hj,he⟩
    have eq : Fin.cast (Nat.zero_add h) x = j := Fin.ext (he.trans (Nat.zero_add _))
    exact eq.symm ▸ hj
  · intro hx
    exact ⟨Fin.cast (Nat.zero_add h) x,hx,(Nat.zero_add _).symm⟩

theorem maskPermutation_unique (I : Finset (Fin h)) (g : GroupN h)
    (hg : Representative (h-I.card) (fun y => y ∈ I) g) :
    g = maskPermutation I :=
  representative_unique hg (maskPermutation_representative I)

end Masks

end Fourier.Young.SignedInduction.Stream
