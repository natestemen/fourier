import Fourier.PieriSeed

/-!
# The missing-cell overlap on the canonical signed strip vectors

When the same cell is added at both ends of a strip, the two lists
of spectators coincide. Every supported output tableau determines a
unique input tableau with that cell moved to the front of the strip.
The normalized cycle entry on this pair is one, and the two strip
amplitudes agree, including their signs. The full sum therefore reduces
to the squared norm of the lifted vector, also for an empty strip.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv PieriDetour

variable {s : Orientation} {p : Cell} {m n h : ℕ}
  {κ : Shape m} {L : Shape (m+1)} {ν : Shape n} {μ : Shape (n+1)}

private theorem comparable {a b : Cell} (h : content a = content b) :
    a ≤ b ∨ b ≤ a := by
  have hh : (a.2 : ℤ) - a.1 = (b.2 : ℤ) - b.1 := Int.cast_injective (α := ℝ) h
  simp only [Prod.le_def]
  omega

/-- Even for different final shapes, an equal prefix of content
sequences forces an equal prefix of cells. -/
theorem prefix_boxes (T : Tableau κ) (S : Tableau ν)
    (he : ∀ i j, i.val = j.val → eigen ν S i = eigen κ T j)
    (i : Fin n) (j : Fin m) (hij : i.val = j.val) : S.box i = T.box j := by
  induction j using WellFoundedLT.induction generalizing i with
  | ind j ih =>
    rcases comparable (a := S.box i) (b := T.box j) (he i j hij) with h | h
    · refine h.eq_or_lt.resolve_right (fun lt => ?_)
      obtain ⟨r,hr,er⟩ := T.earlier j lt
      let k : Fin n := ⟨r.val,by omega⟩
      have hk : k < i := by change r.val < i.val; omega
      exact hk.ne (S.box_injective ((ih r hr k rfl).trans er))
    · symm
      refine h.eq_or_lt.resolve_right (fun lt => ?_)
      obtain ⟨r,hr,er⟩ := S.earlier i lt
      let k : Fin m := ⟨r.val,by omega⟩
      have hk : k < j := by change r.val < j.val; omega
      exact hk.ne (T.box_injective ((ih k hk r rfl).symm.trans er))

section Support

variable (v : Valid s κ.val ν.val) (len : n = m+h) (T : Tableau κ) (S : Tableau ν)
  (hs : vector v len T S ≠ 0)

include hs in
theorem vector_word :
    ∃ τ : Perm (Fin h), eigen ν S =
      (band m n h len.ge).word s (eigen ν (fill v len T)) (v.labels (length_eq κ ν len)) τ := by
  by_contra! bad
  apply hs
  exact Finset.sum_eq_zero (fun τ _ => if_neg (bad τ))

include hs in
theorem vector_prefix (i : Fin n) (j : Fin m) (eq : i.val = j.val) :
    S.box i = T.box j := by
  refine prefix_boxes T S ?_ i j eq
  intro a b hab
  obtain ⟨τ,hτ⟩ := vector_word v len T S hs
  have hn : a ∉ Set.range (band m n h len.ge).slot := by
    rintro ⟨r,hr⟩
    have : m + r.val = a.val := congrArg Fin.val hr
    omega
  exact (congrFun hτ a).trans ((Function.extend_apply' _ _ _ hn).trans
    (fill_before v len T a b hab))

include hs in
theorem vector_initial : S.initial m = (κ.val : Set Cell) := by
  ext c
  change (∃ i, i.val < m ∧ S.box i = c) ↔ c ∈ κ.val
  rw [T.mem_iff]
  constructor
  · rintro ⟨i,hi,rfl⟩
    exact ⟨⟨i.val,hi⟩,(vector_prefix v len T S hs i _ rfl).symm⟩
  · rintro ⟨j,rfl⟩
    exact ⟨⟨j.val,by omega⟩,j.isLt,vector_prefix v len T S hs _ j rfl⟩

end Support

private theorem sorted_unique {x y : Fin h → ℝ}
    (hx : StrictMono x) (hy : StrictMono y)
    (xy : ∀ j, x j ∈ Set.range y) (yx : ∀ j, y j ∈ Set.range x) : x = y := by
  funext i
  induction i using WellFoundedLT.induction with
  | ind i ih =>
    rcases lt_trichotomy (x i) (y i) with lt | he | gt
    · obtain ⟨j,hj⟩ := xy i
      have hji := hy.lt_iff_lt.mp (hj.trans_lt lt)
      exact (hji.ne (hx.injective ((ih j hji).trans hj))).elim
    · exact he
    · obtain ⟨j,hj⟩ := yx i
      have hji := hx.lt_iff_lt.mp (hj.trans_lt gt)
      exact (hji.ne (hy.injective ((ih j hji).symm.trans hj))).elim

section Detour

variable (v : Valid s κ.val ν.val) (w : Valid s L.val μ.val)
    (e : Adds κ.val L.val p) (f : Adds ν.val μ.val p)
    (len : n = m+h) (T : Tableau κ)

include e f in
/-- Both signed fillings use the very same sorted contents. -/
theorem detour_labels : v.labels (length_eq κ ν len) =
    w.labels (length_eq L μ (show n+1 = m+1+h by omega)) := by
  have he : ν.val.cells \ κ.val.cells = μ.val.cells \ L.val.cells := by
    rw [f.cells, e.cells]
    ext d
    by_cases hd : d = p
    · subst d
      simp [f.fresh]
    · simp [hd]
  apply sorted_unique (v.sorted _) (w.sorted _)
  · intro j
    exact w.mem_labels _ (he ▸ (v.order (length_eq κ ν len) j).property)
  · intro j
    exact v.mem_labels _ (he.symm ▸ (w.order (length_eq L μ (show n+1 = m+1+h by omega)) j).property)

private theorem added_last {C : Shape m} {D : Shape (m+1)}
    (edge : Adds C.val D.val p) (P : Tableau C) :
    (addLast edge.le P).box (Fin.last m) = p := by
  obtain ⟨j,hj⟩ := ((addLast edge.le P).mem_iff _).mp edge.mem
  cases j using Fin.lastCases with
  | last => exact hj
  | cast j =>
    rw [addLast_box] at hj
    exact (edge.fresh ((P.mem_iff _).mpr ⟨j,hj⟩)).elim

include len in
private theorem detour_pos (U : Tableau μ)
    (hu : vector w (show n+1 = m+1+h by omega) (addLast e.le T) U ≠ 0) :
    U.box ⟨m,by omega⟩ = p :=
  (vector_prefix w _ _ U hu _ (Fin.last m) rfl).trans (added_last e T)

include len in
private theorem aligned_prefix (S : Tableau ν) (U : Tableau μ)
    (hs : vector v len T S ≠ 0) (pos : U.box ⟨m,by omega⟩ = p)
    (ha : Aligned ⟨m,by omega⟩ U S)
    (i : Fin (n+1)) (j : Fin (m+1)) (hij : i.val = j.val) :
    eigen μ U i = eigen L (addLast e.le T) j := by
  change content (U.box i) = content ((addLast e.le T).box j)
  apply congrArg content
  cases j using Fin.lastCases with
  | last =>
    have hi : i = ⟨m,by omega⟩ := Fin.ext hij
    rw [hi, pos, added_last e T]
  | cast j =>
    let r : Fin n := ⟨j.val,by omega⟩
    have er : r.castSucc = i := Fin.ext hij.symm
    have hr := ha r
    rw [Fin.succAbove_of_castSucc_lt _ _ (show r.castSucc < (⟨m,by omega⟩ : Fin (n+1)) from j.isLt),
      er] at hr
    rw [hr, addLast_box]
    exact vector_prefix v len T S hs r j rfl

include f in
/-- An aligned filling preserves the signed amplitude. -/
theorem detour_amplitude (S : Tableau ν) (U : Tableau μ)
    (hs : vector v len T S ≠ 0) (pos : U.box ⟨m,by omega⟩ = p)
    (ha : Aligned ⟨m,by omega⟩ U S) :
    vector w (show n+1 = m+1+h by omega) (addLast e.le T) U = vector v len T S := by
  let len' : n+1 = m+1+h := by omega
  let A := band m n h len.ge
  let B := band (m+1) (n+1) h len'.ge
  let D := v.labels (length_eq κ ν len)
  obtain ⟨τ,hτ⟩ := vector_word v len T S hs
  have hw : eigen μ U = B.word s (eigen μ U) D τ := by
    funext i
    by_cases hi : i ∈ Set.range B.slot
    · obtain ⟨j,rfl⟩ := hi
      have he : (⟨m,by omega⟩ : Fin (n+1)).succAbove (A.slot j) = B.slot j := by
        rw [Fin.succAbove_of_le_castSucc _ _ (show m ≤ m + j.val by omega)]
        apply Fin.ext
        change m+j.val+1 = m+1+j.val
        omega
      have hj := ha (A.slot j)
      rw [he] at hj
      have ec : eigen μ U (B.slot j) = eigen ν S (A.slot j) := congrArg content hj
      rw [ec, hτ, Interval.inside, Interval.inside]
    · exact (Function.extend_apply' _ _ i hi).symm
  rw [vector_eq w len' _ _ (aligned_prefix v e len T S U hs pos ha),
    ← detour_labels v w e f len]
  change B.amplitude s (eigen μ U) D (eigen μ U) =
    A.amplitude s (eigen ν (fill v len T)) D (eigen ν S)
  exact (congrArg (B.amplitude s (eigen μ U) D) hw).trans
    ((B.on_word s _ (v.separated _) τ).trans
      (((congrArg (A.amplitude s (eigen ν (fill v len T)) D) hτ).trans
        (A.on_word s _ (v.separated _) τ)).symm))

/-- On every supported row the full matrix-vector product selects
exactly the aligned input, with both global normalizations included. -/
theorem detour_row (S : Tableau ν) (hs : vector v len T S ≠ 0) :
    normalization L.val μ.val / normalization κ.val ν.val *
      ((representation (n+1)).rep μ (cycle ⟨m,by omega⟩)⁻¹ *ᵥ
        vector w (show n+1 = m+1+h by omega) (addLast e.le T)) (addLast f.le S) =
      vector v len T S := by
  let i : Fin (n+1) := ⟨m,by omega⟩
  have init : S.initial i.val = (κ.val : Set Cell) := vector_initial v len T S hs
  obtain ⟨U,⟨pos,nz⟩,uniq⟩ := unique_filling S i init e f
  have align : Aligned i U S := by
    by_contra hn
    rw [cycle_entry S U i init e f pos, if_neg hn] at nz
    exact nz rfl
  have coeff := normalized_cycle S U i init e f pos
  rw [if_pos align] at coeff
  rw [old_ratio v.le e f, Matrix.mulVec, dotProduct, Fintype.sum_eq_single U]
  · rw [← mul_assoc, coeff, one_mul]
    exact detour_amplitude v w e f len T S U hs pos align
  · intro X hx
    by_cases he : vector w (show n+1 = m+1+h by omega) (addLast e.le T) X = 0
    · exact mul_eq_zero_of_right _ he
    · apply mul_eq_zero_of_left
      by_contra hn
      exact hx (uniq X ⟨detour_pos (ν := ν) w e len T X he,hn⟩)

/-- The canonical-column detour coefficient is exactly positive one,
for either orientation and including the case of an empty suffix. -/
theorem detour :
    normalization L.val μ.val / normalization κ.val ν.val *
      (lifted v len T f ⬝ᵥ ((representation (n+1)).rep μ (cycle ⟨m,by omega⟩)⁻¹ *ᵥ
        vector w (show n+1 = m+1+h by omega) (addLast e.le T))) = 1 := by
  refine Eq.trans ?_ (lifted_norm v len T f)
  rw [dotProduct, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro U _
  obtain ⟨⟨F,S,g⟩,rfl⟩ := (branchEquiv μ).surjective U
  change _ * (lifted v len T f (addLast g S) * _) = (lifted v len T f (addLast g S))^2
  by_cases he : F = ν
  · subst F
    rw [lifted_apply v len T f S]
    by_cases hs : vector v len T S = 0
    · rw [hs, zero_mul, mul_zero, zero_pow (by decide : 2 ≠ 0)]
    · rw [mul_left_comm, sq]
      exact congrArg (vector v len T S * ·) (detour_row v w e f len T S hs)
  · rw [lifted_other v len T f g he S, zero_mul, mul_zero, zero_pow (by decide : 2 ≠ 0)]

end Detour

end Fourier.Young.StripSeed
