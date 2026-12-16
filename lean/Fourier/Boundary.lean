import Fourier.InterlacedWindow

/-!
# Legal, forced and blocked coordinates for a signed window

Coordinates use zero-based row indices. The original interlacing lists
have one more row than finite columns. Counts above each threshold certify
interlacing independently of the indexing chosen after cancellation.
-/

noncomputable section
namespace Fourier.Boundary
open scoped Classical
variable {n : ℕ}

/-- Decisions for an old box are bits, written as integers so subtraction
is never truncated. -/
theorem old_iff (R S T e : ℤ) (h : e = 0 ∨ e = 1) :
    (S ≥ R - e ∧ R - e ≥ T) ↔
    (S + 1 ≥ R ∧ R ≥ T) ∧ (S + 1 = R → e = 1) ∧ (R = T → e = 0) := by omega

/-- Independent output choices for two neighboring rows. -/
theorem new_iff (R S T f g : ℤ) (hf : f = 0 ∨ f = 1) (hg : g = 0 ∨ g = 1) :
    (S + f ≥ R ∧ R ≥ T + g) ↔
    (S + 1 ≥ R ∧ R ≥ T) ∧ (S + 1 = R → f = 1) ∧ (R = T → g = 0) := by omega

/-- For padded row lengths the two content inequalities are exactly
the one-box interlacing inequalities. -/
theorem content_iff (R S T i : ℤ) :
    (S - i ≥ R - i - 1 ∧ R - i - 1 ≥ T - (i + 1)) ↔
    (S + 1 ≥ R ∧ R ≥ T) := by omega

theorem old_choices (R : Fin n → ℤ) (S : Fin (n+1) → ℤ) (e : Fin n → ℤ)
    (bits : ∀ i, e i = 0 ∨ e i = 1) :
    (∀ i : Fin n, S i.castSucc ≥ R i - e i ∧ R i - e i ≥ S i.succ) ↔
      (∀ i : Fin n, S i.castSucc + 1 ≥ R i ∧ R i ≥ S i.succ) ∧
      (∀ i : Fin n, S i.castSucc + 1 = R i → e i = 1) ∧
      (∀ i : Fin n, R i = S i.succ → e i = 0) := by
  simp only [old_iff _ _ _ _ (bits _), forall_and]

theorem new_choices (R : Fin n → ℤ) (S f : Fin (n+1) → ℤ)
    (bits : ∀ i, f i = 0 ∨ f i = 1) :
    (∀ i : Fin n, S i.castSucc + f i.castSucc ≥ R i ∧ R i ≥ S i.succ + f i.succ) ↔
      (∀ i : Fin n, S i.castSucc + 1 ≥ R i ∧ R i ≥ S i.succ) ∧
      (∀ i : Fin n, S i.castSucc + 1 = R i → f i.castSucc = 1) ∧
      (∀ i : Fin n, R i = S i.succ → f i.succ = 0) := by
  simp only [new_iff _ _ _ _ _ (bits _) (bits _), forall_and]

theorem old_partition (S : Fin (n+1) → ℤ) (κ : Fin n → ℤ)
    (h : ∀ i : Fin n, S i.castSucc ≥ κ i ∧ κ i ≥ S i.succ)
    (hs : Antitone S) : Antitone κ := by
  intro i j hij
  rcases hij.eq_or_lt with rfl | hlt
  · exact le_rfl
  · have he : i.succ ≤ j.castSucc := by simpa [Fin.le_def] using hlt
    exact (h j).1.trans ((hs he).trans (h i).2)

theorem new_partition (R : Fin n → ℤ) (T : Fin (n+1) → ℤ)
    (h : ∀ i : Fin n, T i.castSucc ≥ R i ∧ R i ≥ T i.succ) :
    Antitone T := by
  apply Fin.antitone_iff_succ_le.mpr
  exact fun i => (h i).2.trans (h i).1

structure Nodes (n : ℕ) where
  x : Fin (n+1) → ℤ
  y : Fin n → ℤ
  xd : StrictAnti x
  yd : StrictAnti y
  upper : ∀ i, y i ≤ x i.castSucc
  lower : ∀ i, x i.succ ≤ y i

/-- From two padded partitions to their content lists. -/
def ofRows (R : Fin n → ℕ) (S : Fin (n+1) → ℕ) (hr : Antitone R) (hs : Antitone S)
    (hw : ∀ i : Fin n, S i.castSucc + 1 ≥ R i ∧ R i ≥ S i.succ) : Nodes n where
  x i := (S i : ℤ) - i.val
  y i := (R i : ℤ) - i.val - 1
  xd := by
    intro i j hij
    have h := hs hij.le
    dsimp
    omega
  yd := by
    intro i j hij
    have h := hr hij.le
    dsimp
    omega
  upper i := by have h := hw i; simp only [Fin.val_castSucc]; omega
  lower i := by have h := hw i; simp only [Fin.val_succ]; omega

namespace Nodes
variable (b : Nodes n)

def X : Finset ℤ := Finset.univ.image b.x
def Y : Finset ℤ := Finset.univ.image b.y
def blocked : Finset ℤ := b.Y.filter fun z => ∃ i, b.y i = z ∧ b.x i.succ = z
def forced : Finset ℤ := b.Y.filter fun z => ∃ i, b.y i = z ∧ b.x i.castSucc = z
def activeX : Finset ℤ := b.X \ b.blocked
def activeY : Finset ℤ := b.Y \ b.blocked
def freeX : Finset ℤ := b.X \ b.Y
def freeY : Finset ℤ := b.Y \ b.X

@[simp] theorem mem_X (z : ℤ) : z ∈ b.X ↔ ∃ i, b.x i = z := by simp [X]
@[simp] theorem mem_Y (z : ℤ) : z ∈ b.Y ↔ ∃ i, b.y i = z := by simp [Y]
@[simp] theorem mem_blocked (z : ℤ) :
    z ∈ b.blocked ↔ ∃ i, b.y i = z ∧ b.x i.succ = z := by
  simp only [blocked, Finset.mem_filter, mem_Y]
  exact and_iff_right_of_imp fun ⟨i,hi,_⟩ => ⟨i,hi⟩
@[simp] theorem mem_forced (z : ℤ) :
    z ∈ b.forced ↔ ∃ i, b.y i = z ∧ b.x i.castSucc = z := by
  simp only [forced, Finset.mem_filter, mem_Y]
  exact and_iff_right_of_imp fun ⟨i,hi,_⟩ => ⟨i,hi⟩

theorem ties_disjoint : Disjoint b.blocked b.forced := by
  apply Finset.disjoint_left.mpr
  intro z hz he
  obtain ⟨i, hi, h₁⟩ := (b.mem_blocked z).mp hz
  obtain ⟨j, hj, h₂⟩ := (b.mem_forced z).mp he
  have e := b.yd.injective (hi.trans hj.symm)
  have e' := b.xd.injective (h₁.trans h₂.symm)
  have hx := congrArg Fin.val e'
  simp only [Fin.val_succ, Fin.val_castSucc] at hx
  omega

theorem ties : b.X ∩ b.Y = b.blocked ∪ b.forced := by
  ext z
  simp only [Finset.mem_inter, Finset.mem_union, mem_X, mem_Y, mem_blocked, mem_forced]
  constructor
  · rintro ⟨⟨j,hj⟩, ⟨i,hi⟩⟩
    have hu := b.upper i
    have hl := b.lower i
    have h₁ : i.castSucc ≤ j := le_of_not_gt fun h => by have := b.xd h; omega
    have h₂ : j ≤ i.succ := le_of_not_gt fun h => by have := b.xd h; omega
    have js := Fin.val_succ i
    have jc := Fin.val_castSucc i
    rcases (show j = i.succ ∨ j = i.castSucc by omega) with rfl | rfl
    · exact Or.inl ⟨i,hi,hj⟩
    · exact Or.inr ⟨i,hi,hj⟩
  · rintro (⟨i,hi,hj⟩|⟨i,hi,hj⟩) <;> exact ⟨⟨_,hj⟩,i,hi⟩

theorem active_ties : b.activeX ∩ b.activeY = b.forced := by
  ext z
  have h := Finset.ext_iff.mp b.ties z
  have h' : z ∈ b.blocked → z ∉ b.forced := fun hz => Finset.disjoint_left.mp b.ties_disjoint hz
  simp only [activeX, activeY, Finset.mem_sdiff, Finset.mem_inter, Finset.mem_union] at *
  tauto

/-- Consecutive surviving old contents force their lower endpoint. -/
theorem neighbor {z : ℤ} (h : z ∈ b.activeY) (h' : z+1 ∈ b.activeY) : z ∈ b.forced := by
  obtain ⟨hy, _⟩ := Finset.mem_sdiff.mp h
  obtain ⟨hy', hn⟩ := Finset.mem_sdiff.mp h'
  obtain ⟨i, hi⟩ := (b.mem_Y _).mp hy'
  obtain ⟨j, hj⟩ := (b.mem_Y _).mp hy
  have hij : i < j := lt_of_not_ge fun hji => by have := b.yd.antitone hji; omega
  have hx : b.x i.succ ≠ z+1 := fun he => hn ((b.mem_blocked _).mpr ⟨i,hi,he⟩)
  have ht := b.xd.antitone (show i.succ ≤ j.castSucc by simpa [Fin.le_def] using hij)
  have hl := b.lower i
  have hu := b.upper j
  exact (b.mem_forced _).mpr ⟨j,hj,by omega⟩


theorem free_card : b.freeX.card = b.freeY.card + 1 := by
  have hx : b.X.card = n+1 := by
    rw [X, Finset.card_image_of_injective _ b.xd.injective]
    simp
  have hy : b.Y.card = n := by
    rw [Y, Finset.card_image_of_injective _ b.yd.injective]
    simp
  have h₁ := Finset.card_sdiff_add_card_inter b.X b.Y
  have h₂ := Finset.card_sdiff_add_card_inter b.Y b.X
  rw [Finset.inter_comm] at h₂
  unfold freeX freeY
  omega

/-- The rank inequalities characterize interlacing even after erasing
pairs from the two lists. -/
def above (A : Finset ℤ) (z : ℤ) := (A.filter (z < ·)).card

theorem rank (z : ℤ) :
    above b.Y z ≤ above b.X z ∧ above b.X z ≤ above b.Y z + 1 := by
  simp only [above, X, Y, Finset.card_filter, Finset.sum_image b.xd.injective.injOn,
    Finset.sum_image b.yd.injective.injOn]
  constructor
  · rw [Fin.sum_univ_castSucc (fun i => if z < b.x i then 1 else 0)]
    apply le_trans _ (Nat.le_add_right _ _)
    refine Finset.sum_le_sum fun i _ => ?_
    have := b.upper i
    split_ifs <;> omega
  · rw [Fin.sum_univ_succ (fun i => if z < b.x i then 1 else 0), Nat.add_comm]
    apply Nat.add_le_add _ (by split <;> omega)
    refine Finset.sum_le_sum fun i _ => ?_
    have := b.lower i
    split_ifs <;> omega

private theorem rank_sub (A B : Finset ℤ) (z : ℤ) :
    above (A \ B) z + above (A ∩ B) z = above A z := by
  unfold above
  have he : ((A \ B).filter (z < ·)) = (A.filter (z < ·)) \ B := by
    ext i
    simp only [Finset.mem_filter, Finset.mem_sdiff]
    tauto
  rw [he, ← Finset.filter_inter, Finset.card_sdiff_add_card_inter]

/-- The free lists are disjoint and interlace with the row list first.
In descending order the difference in prefix sizes is always zero or one. -/
theorem strict_interlacing : Disjoint b.freeX b.freeY ∧
    ∀ z, above b.freeY z ≤ above b.freeX z ∧ above b.freeX z ≤ above b.freeY z + 1 := by
  constructor
  · exact Finset.disjoint_left.mpr fun _ hx hy =>
      (Finset.mem_sdiff.mp hx).2 (Finset.mem_sdiff.mp hy).1
  intro z
  have h := b.rank z
  have hx := rank_sub b.X b.Y z
  have hy := rank_sub b.Y b.X z
  rw [Finset.inter_comm] at hy
  unfold freeX freeY
  omega

/-- Align the star with the first row and each ordinary column with the
row below it. A blocked pair now occupies a single index. -/
def keep : Finset (Fin (n+1)) := Finset.univ.filter fun i => b.x i ∉ b.blocked

@[simp] theorem keep_zero : 0 ∈ b.keep := by
  simp only [keep, Finset.mem_filter, Finset.mem_univ, true_and, mem_blocked]
  rintro ⟨i, _, he⟩
  exact Fin.succ_ne_zero i (b.xd.injective he)

theorem keep_succ (i : Fin n) : i.succ ∈ b.keep ↔ b.x i.succ < b.y i := by
  simp only [keep, Finset.mem_filter, Finset.mem_univ, true_and, mem_blocked]
  constructor
  · intro hn
    exact lt_of_le_of_ne (b.lower i) fun e => hn ⟨i,e.symm,rfl⟩
  · rintro h ⟨j, hj, he⟩
    have := Fin.succ_injective n (b.xd.injective he)
    subst j
    omega

def prevSet (i : Fin (n+1)) := b.keep.filter fun j => j < i ∨ i = 0
theorem prev_nonempty (i : Fin (n+1)) : (b.prevSet i).Nonempty :=
  ⟨0, Finset.mem_filter.mpr ⟨b.keep_zero, (Fin.zero_le i).eq_or_lt.symm.imp_right Eq.symm⟩⟩

def prev (i : b.keep) : b.keep :=
  ⟨(b.prevSet i.val).max' (b.prev_nonempty _),
    (Finset.mem_filter.mp (Finset.max'_mem _ _)).1⟩

theorem prev_lt (i : b.keep) (h : i.val ≠ 0) : (b.prev i).val < i.val :=
  (Finset.mem_filter.mp (Finset.max'_mem (b.prevSet i.val) (b.prev_nonempty _))).2.resolve_right h

theorem le_prev (i j : b.keep) (h : j.val < i.val ∨ i.val = 0) : j.val ≤ (b.prev i).val :=
  Finset.le_max' _ _ (Finset.mem_filter.mpr ⟨j.property,h⟩)

theorem prev_inj : Function.Injective b.prev := by
  intro i j he
  have hh := congrArg Subtype.val he
  apply Subtype.ext
  rcases lt_trichotomy i.val j.val with h|h|h
  · have h₁ := b.prev_lt j (ne_of_gt ((Fin.zero_le _).trans_lt h))
    by_cases hi : i.val = 0
    · have := b.le_prev i j (.inr hi); omega
    · have := b.prev_lt i hi
      have := b.le_prev j i (.inl h)
      omega
  · exact h
  · have h₁ := b.prev_lt i (ne_of_gt ((Fin.zero_le _).trans_lt h))
    by_cases hj : j.val = 0
    · have := b.le_prev j i (.inr hj); omega
    · have := b.prev_lt j hj
      have := b.le_prev i j (.inl h)
      omega


/-- Reverse the retained index order to put finite contents in increasing
order and the distinguished position zero (the star) last. -/
abbrev Label := OrderDual ↥b.keep

def rawCol (i : Fin (n+1)) : Option ℝ :=
  Fin.cases none (fun j => some (b.y j : ℝ)) i

def table : SignedWindow.Data b.Label b.Label where
  q i := (b.x (OrderDual.ofDual i).val : ℝ)
  p i := b.rawCol (OrderDual.ofDual i).val
  row _ := 1
  col _ := 1

theorem col_some (a : b.Label) (y : ℝ) (h : b.table.p a = some y) :
    ∃ i : Fin n, (OrderDual.ofDual a).val = i.succ ∧ (b.y i : ℝ) = y := by
  change b.rawCol (OrderDual.ofDual a).val = some y at h
  generalize (OrderDual.ofDual a).val = u at h ⊢
  cases u using Fin.cases with
  | zero => simp [rawCol] at h
  | succ i => exact ⟨i, rfl, Option.some.inj h⟩

theorem rawCol_inj : Function.Injective b.rawCol := by
  intro i j h
  cases i using Fin.cases <;> cases j using Fin.cases <;>
    simp [rawCol, b.yd.injective.eq_iff] at h ⊢
  exact h

def pair : b.Label ≃ b.Label :=
  (OrderDual.ofDual.trans (Equiv.ofBijective b.prev
    (Finite.injective_iff_bijective.mp b.prev_inj))).trans OrderDual.toDual

theorem surviving (a : b.Label) (i : Fin n) (h : (OrderDual.ofDual a).val = i.succ) :
    b.x (OrderDual.ofDual a).val < b.y i := by
  have ha := (OrderDual.ofDual a).property
  rw [h] at ha ⊢
  exact (b.keep_succ i).mp ha

/-- Deleting exactly the blocked pairs supplies all hypotheses of the
signed-window construction, including when no finite column survives.
The temporary row and column weights of the table are overwritten by
the full residue normalization. -/
def interlaced : b.table.Interlaced where
  star := OrderDual.toDual ⟨0, b.keep_zero⟩
  isStar := rfl
  upperRow := b.pair
  z i := b.x (OrderDual.ofDual i).val
  output _ := rfl
  distinct := fun _ _ h => OrderDual.ofDual.injective (Subtype.ext (b.xd.injective h))
  input := by
    intro a y h
    obtain ⟨i, _, hi⟩ := b.col_some a y h
    exact ⟨b.y i,hi.symm⟩
  inputDistinct := fun _ _ h => OrderDual.ofDual.injective (Subtype.ext (b.rawCol_inj h))
  upper := by
    intro a y h
    obtain ⟨i, hi, rfl⟩ := b.col_some a y h
    have hs := b.prev_lt (OrderDual.ofDual a) (by rw [hi]; exact Fin.succ_ne_zero _)
    rw [hi] at hs
    have hu := (b.upper i).trans (b.xd.antitone (Fin.le_castSucc_iff.mpr hs))
    exact Int.cast_le.mpr hu
  lower := by
    intro a c y x ha hc hyx
    obtain ⟨i, hi, rfl⟩ := b.col_some a y ha
    obtain ⟨j, hj, rfl⟩ := b.col_some c x hc
    have hji : j < i := b.yd.lt_iff_gt.mp (Int.cast_lt.mp hyx)
    have he := b.le_prev (OrderDual.ofDual a) (OrderDual.ofDual c)
      (.inl (by rw [hi, hj]; exact Fin.succ_lt_succ_iff.mpr hji))
    exact Int.cast_lt.mpr ((b.xd.antitone he).trans_lt (b.surviving c j hj))
  bottom := by
    intro a y ha
    obtain ⟨i, hi, rfl⟩ := b.col_some a y ha
    have he := b.le_prev ⟨0, b.keep_zero⟩ (OrderDual.ofDual a) (.inr rfl)
    exact Int.cast_lt.mpr ((b.xd.antitone he).trans_lt (b.surviving a i hi))

theorem rows_increasing : StrictMono b.table.q := by
  intro i j hij
  exact Int.cast_lt.mpr (b.xd (show (OrderDual.ofDual j).val < (OrderDual.ofDual i).val from hij))

theorem star_last (a : b.Label) : a ≤ b.interlaced.star :=
  show (0 : Fin (n+1)) ≤ (OrderDual.ofDual a).val from Fin.zero_le _

theorem finite_increasing {a c : b.Label} {y z : ℝ} (ha : b.table.p a = some y)
    (hc : b.table.p c = some z) : a < c ↔ y < z := by
  obtain ⟨i, hi, rfl⟩ := b.col_some a y ha
  obtain ⟨j, hj, rfl⟩ := b.col_some c z hc
  change (OrderDual.ofDual c).val < (OrderDual.ofDual a).val ↔ _
  rw [hi, hj, Fin.succ_lt_succ_iff, Int.cast_lt, b.yd.lt_iff_gt]

theorem active_rows (z : ℤ) :
    z ∈ b.activeX ↔ ∃ a : b.Label, b.table.q a = (z : ℝ) := by
  rw [activeX, Finset.mem_sdiff, mem_X]
  constructor
  · rintro ⟨⟨i,rfl⟩, hn⟩
    exact ⟨OrderDual.toDual ⟨i, Finset.mem_filter.mpr ⟨Finset.mem_univ _,hn⟩⟩, rfl⟩
  · rintro ⟨a,ha⟩
    have he : b.x (OrderDual.ofDual a).val = z := Int.cast_injective ha
    exact ⟨⟨_,he⟩, he ▸ (Finset.mem_filter.mp (OrderDual.ofDual a).property).2⟩

theorem active_cols (z : ℤ) :
    z ∈ b.activeY ↔ ∃ a : b.Label, b.table.p a = some (z : ℝ) := by
  rw [activeY, Finset.mem_sdiff, mem_Y]
  constructor
  · rintro ⟨⟨i,rfl⟩, hn⟩
    have hlt := lt_of_le_of_ne (b.lower i) fun he => hn ((b.mem_blocked _).mpr ⟨i,rfl,he⟩)
    exact ⟨OrderDual.toDual ⟨i.succ, (b.keep_succ i).mpr hlt⟩, rfl⟩
  · rintro ⟨a, ha⟩
    obtain ⟨i, hi, he⟩ := b.col_some a _ ha
    have hz : b.y i = z := Int.cast_injective he
    refine ⟨⟨i,hz⟩, ?_⟩
    intro hb
    obtain ⟨j,hj,hx⟩ := (b.mem_blocked _).mp hb
    have hji := b.yd.injective (hj.trans hz.symm)
    subst j
    have hs := b.surviving a i hi
    rw [hi, hx, hz] at hs
    exact lt_irrefl _ hs

end Nodes
end Fourier.Boundary
