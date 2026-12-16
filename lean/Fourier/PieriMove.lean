import Fourier.GridTransfer
import Fourier.StripAction

/-!
# The signed Pieri move

The distinguished old letter has zero-based index `m` in `Fin (n+1)`.
Move it to the final position with the inverse cycle transversal. The
left and right signed intervals are [m,n) and [m+1,n+1).
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.PieriMove

open Contents Equiv Strip

variable {n k : ℕ}

def left (m : Fin n) (k : ℕ) (h : m.val + k = n) : Interval (n+1) k where
  slot i := ⟨m.val + i.val, by omega⟩
  inj := by intro i j e; apply Fin.ext; have := congrArg Fin.val e; simp only at this; omega
  adj := by intro i j e; simp only; omega

def right (m : Fin n) (k : ℕ) (h : m.val + k = n) : Interval (n+1) k where
  slot i := ⟨m.val + 1 + i.val, by omega⟩
  inj := by intro i j e; apply Fin.ext; have := congrArg Fin.val e; simp only at this; omega
  adj := by intro i j e; simp only; omega

/-- The overlap of the two displaced strips, including the empty
intersection in the one-letter case. -/
def middle (m : Fin n) (h : ℕ) (hk : m.val + (h+1) = n) : Interval (n+1) h where
  slot i := ⟨m.val + 1 + i.val, by omega⟩
  inj := by intro i j e; apply Fin.ext; have := congrArg Fin.val e; simp only at this; omega
  adj := by intro i j e; simp only; omega

section Slots

variable (m : Fin n) {h : ℕ} (hk : m.val + (h+1) = n)

theorem left_middle (j : Fin h) :
    (left m (h+1) hk).slot j.succ = (middle m h hk).slot j := by
  apply Fin.ext
  change m.val + (j.val + 1) = m.val + 1 + j.val
  omega

theorem right_middle (j : Fin h) :
    (right m (h+1) hk).slot j.castSucc = (middle m h hk).slot j := rfl

@[simp] theorem left_first : (left m (h+1) hk).slot 0 = m.castSucc := rfl

@[simp] theorem right_last :
    (right m (h+1) hk).slot (Fin.last h) = Fin.last n := by
  apply Fin.ext
  change m.val + 1 + h = n
  omega

theorem left_out : (left m (h+1) hk).slot 0 ∉ Set.range (right m (h+1) hk).slot := by
  rw [left_first]
  rintro ⟨j, hj⟩
  have he := congrArg Fin.val hj
  change m.val + 1 + j.val = m.val at he
  omega

end Slots

/-- The permutation `s_(n-1) ⋯ s_m`, in zero-based notation. -/
def move (m : Fin (n+1)) : GroupN (n+1) := (cycle m)⁻¹

theorem move_self (m : Fin (n+1)) : move m m = Fin.last n :=
  Perm.inv_eq_iff_eq.mpr (cycle_last m).symm

theorem move_earlier {m a : Fin (n+1)} (h : a < m) : move m a = a := by
  apply Perm.inv_eq_iff_eq.mpr
  cases a using Fin.lastCases with
  | last => exact (not_lt_of_ge m.le_last h).elim
  | cast a => rw [cycle_cast, if_pos (show a.val < m.val from h)]

theorem move_shift (m : Fin (n+1)) (a : Fin n) (h : m.val ≤ a.val) :
    move m a.succ = a.castSucc := by
  apply Perm.inv_eq_iff_eq.mpr
  rw [cycle_cast, if_neg (not_lt.mpr h)]

/-- Splitting off the endpoint transposition realizes the smaller move. -/
theorem move_head (m : Fin n) :
    move m.castSucc = swap m.castSucc (Fin.last n) * move m.succ := by
  have h : cycle m.castSucc = cycle m.succ * swap m.castSucc (Fin.last n) := by
    ext a
    rw [Perm.mul_apply]
    cases a using Fin.lastCases with
    | last =>
      rw [cycle_last, swap_apply_right, cycle_cast, if_pos (by simp)]
    | cast a =>
      by_cases he : a = m
      · subst a
        rw [swap_apply_left, cycle_last, cycle_cast, if_neg (by simp)]
      · rw [swap_apply_of_ne_of_ne (mt Fin.castSucc_inj.mp he) a.castSucc_ne_last,
          cycle_cast, cycle_cast]
        simp only [Fin.val_succ, Fin.val_castSucc]
        split_ifs <;> first | rfl | omega
  rw [move, h, mul_inv_rev, swap_inv, move]

theorem move_step (m : Fin n) :
    move m.castSucc = move m.succ * swap m.castSucc m.succ := by
  rw [move_head, mul_swap_eq_swap_mul, move_self,
    move_earlier (show m.castSucc < m.succ by rw [Fin.lt_def]; simp)]

theorem cancel_head (m : Fin n) :
    swap m.castSucc (Fin.last n) * move m.castSucc = move m.succ := by
  rw [move_head, ← mul_assoc, swap_mul_self, one_mul]

abbrev mat (μ : Shape (n+1)) := (representation (n+1)).rep μ
abbrev J (μ : Shape (n+1)) := jm (representation (n+1)) μ
def band (m : Fin (n+1)) := earlier (Fin.last n) \ earlier m

theorem mem_band {m i : Fin (n+1)} :
    i ∈ band m ↔ m.val ≤ i.val ∧ i.val < n := by
  simp only [band, earlier, Finset.mem_sdiff, Finset.mem_filter, Finset.mem_univ,
    true_and, Fin.lt_def, Fin.val_last, not_lt, and_comm]

private theorem earlier_mono (m : Fin (n+1)) : earlier m ⊆ earlier (Fin.last n) := by
  intro i hi
  exact Finset.mem_filter.mpr ⟨Finset.mem_univ _, ((Finset.mem_filter.mp hi).2).trans_le m.le_last⟩

theorem band_count (m : Fin (n+1)) : (band m).card = n-m.val := by
  have h (i : Fin (n+1)) : earlier i = Finset.Iio i := by ext; simp [earlier]
  rw [band, Finset.card_sdiff_of_subset (earlier_mono m), h, h, Fin.card_Iio, Fin.card_Iio,
    Fin.val_last]

/-- Terms before `m` cancel individually because the move fixes all
earlier positions. The remaining terms are actual transpositions. -/
theorem commutator (μ : Shape (n+1)) (m : Fin (n+1)) :
    J μ (Fin.last n) * mat μ (move m) - mat μ (move m) * J μ m =
      ∑ r ∈ band m, mat μ (swap r (Fin.last n)) * mat μ (move m) := by
  have h : mat μ (move m) * J μ m =
      ∑ r ∈ earlier m, mat μ (swap r (Fin.last n)) * mat μ (move m) := by
    unfold mat J jm
    rw [Matrix.mul_sum]
    refine Finset.sum_congr rfl (fun r hr => ?_)
    rw [← (representation _).mul, ← (representation _).mul,
      mul_swap_eq_swap_mul, move_self, move_earlier (Finset.mem_filter.mp hr).2]
  rw [h, J, jm, Matrix.sum_mul, sub_eq_iff_eq_add]
  exact (Finset.sum_sdiff (earlier_mono m)).symm

variable {μ : Shape (n+1)} {σ : ℝ} {L R : Tableau μ → ℝ} {m : Fin n}

/-- Signed under the adjacent generators of the half-open interval
`[lo,hi)`. The proof does not ask for any nonadjacent eigencondition. -/
def Signed (μ : Shape (n+1)) (σ : ℝ) (lo hi : ℕ) (V : Tableau μ → ℝ) : Prop :=
  ∀ i j : Fin (n+1), i.val + 1 = j.val → lo ≤ i.val → j.val < hi →
    mat μ (swap i j) *ᵥ V = σ • V

theorem signed_move {lo : ℕ} (h : Signed μ σ lo (n+1) R)
    (a : Fin (n+1)) (ha : lo ≤ a.val) :
    mat μ (move a) *ᵥ R = σ ^ (n - a.val) • R := by
  induction a using Fin.reverseInduction with
  | last =>
    simp [move, Grid.cycle_stop, mat, (representation _).one]
  | cast i ih =>
    have hs := h i.castSucc i.succ rfl ha i.succ.isLt
    have hi := ih (ha.trans (Nat.le_succ _))
    have he : n - i.val = n - (i.val+1) + 1 := by omega
    unfold mat at hs hi ⊢
    rw [move_step, (representation _).mul, ← Matrix.mulVec_mulVec,
      hs, Matrix.mulVec_smul, hi, Fin.val_succ, Fin.val_castSucc, he, pow_succ', mul_smul]

/-- Conjugating by `move` shifts the ket's signed interval to the
one immediately to its left. -/
theorem shifted (h : Signed μ σ (m.val+1) (n+1) R) :
    Signed μ σ m.val n (mat μ (move m.castSucc) *ᵥ R) := by
  intro i j hij hlo hhi
  let u : Fin n := ⟨i.val, by omega⟩
  let v : Fin n := ⟨j.val, hhi⟩
  have he : swap i j * move m.castSucc = move m.castSucc * swap u.succ v.succ := by
    rw [mul_swap_eq_swap_mul, move_shift _ u hlo,
      move_shift _ v (show m.val ≤ j.val by omega)]
    rfl
  have hs := h u.succ v.succ (by simp [u,v,hij]) (by simp [u,hlo]) v.succ.isLt
  unfold mat at hs ⊢
  rw [Matrix.mulVec_mulVec, ← (representation _).mul, he, (representation _).mul,
    ← Matrix.mulVec_mulVec, hs, Matrix.mulVec_smul]

theorem symmetry (μ : Shape (n+1)) (i j : Fin (n+1)) :
    (mat μ (swap i j))ᵀ = mat μ (swap i j) := by
  unfold mat
  rw [← (representation _).inv, swap_inv]

/-- Neighboring terms agree because the same sign is acquired on
both sides. -/
private theorem neighbor {a b : Fin (n+1)} (hs : σ ≠ 0)
    (ha : a.val < n) (hb : b.val < n)
    (hl : mat μ (swap a b) *ᵥ L = σ • L)
    (hr : mat μ (swap a b) *ᵥ R = σ • R) :
    L ⬝ᵥ (mat μ (swap a (Fin.last n)) *ᵥ R) =
      L ⬝ᵥ (mat μ (swap b (Fin.last n)) *ᵥ R) := by
  have hlast : (Fin.last n).val = n := rfl
  have he : mat μ (swap a b) * mat μ (swap a (Fin.last n)) =
      mat μ (swap b (Fin.last n)) * mat μ (swap a b) := by
    unfold mat
    rw [← (representation _).mul, ← (representation _).mul, mul_swap_eq_swap_mul,
      swap_apply_left, swap_apply_of_ne_of_ne (by omega) (by omega)]
  apply mul_left_cancel₀ hs
  rw [← smul_eq_mul, ← smul_dotProduct, ← hl,
    ← symmetry μ a b, Matrix.mulVec_transpose, ← Matrix.dotProduct_mulVec,
    Matrix.mulVec_mulVec, he, ← Matrix.mulVec_mulVec, hr, Matrix.mulVec_smul, dotProduct_smul, smul_eq_mul]

theorem equal_terms (hs : σ ≠ 0) (hl : Signed μ σ m.val n L)
    (hr : Signed μ σ m.val n R) (a : Fin (n+1)) (ha : a ∈ band m.castSucc) :
    L ⬝ᵥ (mat μ (swap a (Fin.last n)) *ᵥ R) =
      L ⬝ᵥ (mat μ (swap m.castSucc (Fin.last n)) *ᵥ R) := by
  induction a using WellFoundedLT.induction with
  | ind a ih =>
    obtain ⟨hlo,hhi⟩ := mem_band.mp ha
    by_cases he : a.val = m.val
    · rw [show a = m.castSucc from Fin.ext he]
    have hcast : m.castSucc.val = m.val := rfl
    let b : Fin (n+1) := ⟨a.val - 1, by omega⟩
    have hb : b.val + 1 = a.val := by dsimp [b]; omega
    have hb' : m.val ≤ b.val := by omega
    have hh := neighbor hs (show b.val < n by omega) hhi
      (hl b a hb hb' hhi) (hr b a hb hb' hhi)
    exact hh.symm.trans (ih b (by omega) (mem_band.mpr ⟨hb', by omega⟩))

def K (μ : Shape (n+1)) (m : Fin n) (L R : Tableau μ → ℝ) :=
  L ⬝ᵥ (mat μ (move m.castSucc) *ᵥ R)

/-- The endpoint commutator for arbitrary signed vectors in a Young
block. The smaller cycle after cancellation has `k-1` generators. -/
theorem identity {p q : ℝ} (hk : m.val + k = n) (hs : σ ≠ 0)
    (hl : Signed μ σ m.val n L) (hr : Signed μ σ (m.val+1) (n+1) R)
    (hjL : J μ (Fin.last n) *ᵥ L = q • L)
    (hjR : J μ m.castSucc *ᵥ R = p • R) :
    (q-p) * K μ m L R = k * σ^(k-1) * (L ⬝ᵥ R) := by
  have hj : (J μ (Fin.last n))ᵀ = J μ (Fin.last n) := by
    unfold J jm
    rw [Matrix.transpose_sum]
    exact Finset.sum_congr rfl (fun i _ => symmetry μ i _)
  have hl' : L ᵥ* J μ (Fin.last n) = q • L := by
    rw [← Matrix.mulVec_transpose, hj, hjL]
  have hm := congrArg (fun A => L ⬝ᵥ (A *ᵥ R)) (commutator μ m.castSucc)
  dsimp only at hm
  rw [Matrix.sub_mulVec, dotProduct_sub, ← Matrix.mulVec_mulVec, Matrix.dotProduct_mulVec,
    hl', smul_dotProduct, ← Matrix.mulVec_mulVec, hjR, Matrix.mulVec_smul, dotProduct_smul,
    smul_eq_mul, smul_eq_mul, ← sub_mul, Matrix.sum_mulVec, dotProduct_sum] at hm
  have he (a : Fin (n+1)) (ha : a ∈ band m.castSucc) :
      L ⬝ᵥ ((mat μ (swap a (Fin.last n)) * mat μ (move m.castSucc)) *ᵥ R) =
        σ^(k-1) * (L ⬝ᵥ R) := by
    rw [← Matrix.mulVec_mulVec, equal_terms hs hl (shifted hr) a ha,
      Matrix.mulVec_mulVec]
    unfold mat
    rw [← (representation _).mul, cancel_head, signed_move hr m.succ le_rfl,
      dotProduct_smul, smul_eq_mul, Fin.val_succ, show n-(m.val+1) = k-1 by omega]
  unfold K
  rw [hm, Finset.sum_eq_card_nsmul he, band_count, Fin.val_castSucc,
    show n-m.val = k by omega, nsmul_eq_mul, mul_assoc]

/-- A strip embedded in consecutive slots has the required signed
character even if some formal words do not correspond to tableaux. -/
theorem signed_interval (μ : Shape (n+1)) (A : Interval (n+1) k)
    (s : Orientation) (u : Word.W (n+1)) {x : Fin k → ℝ} (hx : Triangular.Separated x)
    {lo hi : ℕ} (slots : ∀ i, (A.slot i).val = lo + i.val) (endpt : lo+k = hi) :
    Signed μ s.phase lo hi (restrict μ (A.amplitude s u x)) := by
  intro i j hij hlo hhi
  let a : Fin k := ⟨i.val-lo, by omega⟩
  let b : Fin k := ⟨j.val-lo, by omega⟩
  have hai : A.slot a = i := Fin.ext (by rw [slots]; dsimp [a]; omega)
  have hbj : A.slot b = j := Fin.ext (by rw [slots]; dsimp [b]; omega)
  have h := A.generator s u μ hx (i := a) (j := b) (by dsimp [a,b]; omega)
  rw [hai, hbj] at h
  unfold mat
  rw [representation_swap μ i j hij]
  exact h

/-- A fixed slot outside the interval has the prescribed content on
the support of the strip. This derives the endpoint eigenvalue from
Jucys–Murphy diagonalization. -/
theorem endpoint (μ : Shape (n+1)) (A : Interval (n+1) k) (s : Orientation)
    (u : Word.W (n+1)) (x : Fin k → ℝ) (i : Fin (n+1))
    (hi : i ∉ Set.range A.slot) :
    J μ i *ᵥ restrict μ (A.amplitude s u x) =
      u i • restrict μ (A.amplitude s u x) := by
  unfold J
  rw [Young.diagonal (generator_laws _)]
  funext T
  rw [Matrix.mulVec_diagonal, Pi.smul_apply, smul_eq_mul]
  change eigen μ T i * A.amplitude s u x (eigen μ T) =
    u i * A.amplitude s u x (eigen μ T)
  unfold Interval.amplitude
  rw [Finset.mul_sum, Finset.mul_sum]
  refine Finset.sum_congr rfl (fun τ _ => ?_)
  split
  next he =>
    rw [he, Interval.word, Function.extend_apply' _ _ _ hi]
  next => simp

/-- The local commutator on concrete strip vectors. The spectators may
be different on the two sides. The endpoint contents are physical. -/
theorem interval_identity (μ : Shape (n+1)) (m : Fin n) (hk : m.val + k = n)
    (s : Orientation) (u w : Word.W (n+1)) {x y : Fin k → ℝ}
    (hx : Triangular.Separated x) (hy : Triangular.Separated y) :
    let L := restrict μ ((left m k hk).amplitude s u x)
    let R := restrict μ ((right m k hk).amplitude s w y)
    (u (Fin.last n) - w m.castSucc) * K μ m L R =
      k * s.phase^(k-1) * (L ⬝ᵥ R) := by
  dsimp only
  apply identity hk (show s.phase ≠ 0 by cases s <;> norm_num [Orientation.phase])
  · exact signed_interval μ (left m k hk) s u hx (fun _ => rfl) hk
  · exact signed_interval μ (right m k hk) s w hy (fun _ => rfl) (by omega)
  · apply endpoint
    rintro ⟨i, hi⟩
    have he := congrArg Fin.val hi
    change m.val + i.val = n at he
    omega
  · apply endpoint
    rintro ⟨i, hi⟩
    have he := congrArg Fin.val hi
    change m.val + 1 + i.val = m.val at he
    omega

end Fourier.Young.PieriMove
