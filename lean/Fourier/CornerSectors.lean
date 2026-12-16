import Fourier.CornerLabels
import Fourier.SignedTile

/-!
# Geometric sectors of a signed tile

The incoming interior shape is a valley. Each changed row costs one
input slot and the remaining slot, if any, is the star. The outgoing
interior shape is a peak with one changed row per output slot. Both
directions are computed from row lengths, with no choice of a matching
between finite types.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow

open YoungDiagram Boundary RectangleSchedule
variable {R S : YoungDiagram} {h : ℕ} (c : Compatible R S)

abbrev Valley (R S : YoungDiagram) (h : ℕ) :=
  {K : YoungDiagram // Vertical K R ∧ Horizontal K S ∧
    (R.card = K.card + h ∨ R.card + 1 = K.card + h)}

abbrev Peak (R S : YoungDiagram) (h : ℕ) :=
  {T : YoungDiagram // Horizontal R T ∧ Vertical S T ∧ T.card = S.card + h}

private def rowsShape (f : ℕ → ℕ) (anti : Antitone f) (n : ℕ) : YoungDiagram :=
  YoungDiagram.ofRowLens (List.ofFn (fun i : Fin n => f i.val)) (by
    rw [List.sortedGE_iff_pairwise, List.pairwise_iff_getElem]
    intro i j hi hj hij
    simp only [List.getElem_ofFn]
    exact anti hij.le)

private theorem rowsShape_len (f : ℕ → ℕ) (anti : Antitone f) (n : ℕ)
    (last : f n = 0) (i : ℕ) : (rowsShape f anti n).rowLen i = f i := by
  by_cases hi : i < n
  · unfold rowsShape
    rw [YoungDiagram.rowLen_ofRowLens (i := ⟨i, by simpa using hi⟩)]
    simp
  · have hz : f i = 0 := Nat.eq_zero_of_le_zero ((anti (le_of_not_gt hi)).trans_eq last)
    rw [hz]
    by_contra! hn
    have hm : (i,0) ∈ rowsShape f anti n := mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hn)
    obtain ⟨hlt,_⟩ := YoungDiagram.mem_ofRowLens.mp hm
    simp at hlt
    omega

private theorem card_rows (D : YoungDiagram) (n : ℕ) (last : D.rowLen n = 0) :
    D.card = ∑ i ∈ Finset.range n, D.rowLen i := by
  have within : (D.cells : Set (ℕ × ℕ)).MapsTo Prod.fst (Finset.range n) := by
    rintro ⟨i,j⟩ hm
    apply Finset.mem_range.mpr
    by_contra! hn
    have h := D.rowLen_anti n i hn
    have := mem_iff_lt_rowLen.mp hm
    omega
  change D.cells.card = _
  rw [Finset.card_eq_sum_card_fiberwise within]
  apply Finset.sum_congr rfl
  intro i _
  rw [YoungDiagram.rowLen_eq_card]
  rfl

private theorem count_slots (F : Finset ℕ) (a : ∀ j ∈ F, Active R S j) :
    (∑ i ∈ Finset.range (R.card+S.card+1), if i ∈ F then 1 else 0) = F.card := by
  rw [← Finset.sum_filter, Finset.sum_const, smul_eq_mul, mul_one]
  congr 1
  ext i
  exact Finset.mem_filter.trans (and_iff_right_of_imp fun hi =>
    Finset.mem_range.mpr (Nat.lt_succ_of_le (active_bound (a i hi))))


/-- Slot zero contributes to the exterior degree but removes no old cell. -/
private theorem old_count {K : YoungDiagram} (F : Finset ℕ) (a : ∀ j ∈ F, Active R S j)
    (gap : ∀ i, R.rowLen i = K.rowLen i + if i+1 ∈ F then 1 else 0) :
    R.card + (if 0 ∈ F then 1 else 0) = K.card + F.card := by
  have last := (padded R S).1
  have last' : K.rowLen (R.card+S.card) = 0 := by have := gap (R.card+S.card); omega
  have cnt := count_slots F a
  rw [Finset.sum_range_succ'] at cnt
  have calcR := card_rows R _ last
  simp_rw [gap] at calcR
  rw [Finset.sum_add_distrib, ← card_rows K _ last'] at calcR
  omega

private theorem new_count {T : YoungDiagram} (F : Finset ℕ) (a : ∀ j ∈ F, Active R S j)
    (gap : ∀ i, T.rowLen i = S.rowLen i + if i ∈ F then 1 else 0) :
    T.card = S.card + F.card := by
  have last : S.rowLen (R.card+S.card+1) = 0 :=
    Nat.eq_zero_of_le_zero ((S.rowLen_anti _ _ (Nat.le_succ _)).trans_eq (padded R S).2)
  have last' : T.rowLen (R.card+S.card+1) = 0 := by
    have ne : R.card+S.card+1 ∉ F := fun m => (Nat.not_succ_le_self _) (active_bound (a _ m))
    rw [gap, last, if_neg ne]
  have calcT := card_rows T _ last'
  simp_rw [gap] at calcT
  rw [Finset.sum_add_distrib, ← card_rows S _ last, count_slots F a] at calcT
  exact calcT

private def oldLen (R : YoungDiagram) (F : Finset ℕ) (i : ℕ) : ℕ :=
  R.rowLen i - if i+1 ∈ F then 1 else 0

private def newLen (S : YoungDiagram) (F : Finset ℕ) (i : ℕ) : ℕ :=
  S.rowLen i + if i ∈ F then 1 else 0

section Valley
variable (F : Raw R S h false)

private theorem old_gap (i : ℕ) :
    R.rowLen i = oldLen R F.val i + if i+1 ∈ F.val then 1 else 0 := by
  unfold oldLen
  split
  next mem =>
    have : S.rowLen (i+1) < R.rowLen i := F.property.2.1 _ mem
    omega
  next => omega

include c in
private theorem old_bounds (i : ℕ) :
    oldLen R F.val i ≤ S.rowLen i ∧ S.rowLen (i+1) ≤ oldLen R F.val i := by
  have hc := c i
  have ht : R.rowLen i = S.rowLen i + 1 → i+1 ∈ F.val := F.property.2.2 i
  have hb : i+1 ∈ F.val → S.rowLen (i+1) < R.rowLen i := F.property.2.1 (i+1)
  unfold oldLen
  split
  next m => have := hb m; omega
  next m => have := mt ht m; omega

include c in
private theorem old_anti : Antitone (oldLen R F.val) :=
  antitone_nat_of_succ_le fun i => (old_bounds c F (i+1)).1.trans (old_bounds c F i).2

private def lowerDiagram := rowsShape (oldLen R F.val) (old_anti c F) (R.card + S.card)

private theorem lower_len (i : ℕ) :
    (lowerDiagram c F).rowLen i = oldLen R F.val i := by
  apply rowsShape_len
  simp [oldLen, (padded R S).1]

def toValley : Valley R S h := by
  refine ⟨lowerDiagram c F, vertical_iff.mpr ?_, horizontal_iff.mpr ?_, ?_⟩
  · intro i
    rw [lower_len]
    have := old_gap F i
    split_ifs at this <;> omega
  · intro i
    rw [lower_len]
    exact old_bounds c F i
  · have hgap (i : ℕ) : R.rowLen i =
        (lowerDiagram c F).rowLen i + if i+1 ∈ F.val then 1 else 0 := by
      rw [lower_len]
      exact old_gap F i
    have cnt := old_count F.val F.property.2.1 hgap
    rw [F.property.1] at cnt
    split_ifs at cnt <;> omega

theorem valley_gap (i : ℕ) :
    R.rowLen i = (toValley c F).val.rowLen i + if i+1 ∈ F.val then 1 else 0 := by
  change R.rowLen i = (lowerDiagram c F).rowLen i + _
  rw [lower_len]
  exact old_gap F i

theorem valley_star :
    0 ∈ F.val ↔ R.card + 1 = (toValley c F).val.card + h := by
  have cnt := old_count F.val F.property.2.1 (valley_gap c F)
  rw [F.property.1] at cnt
  by_cases m : 0 ∈ F.val <;> simp [m] at cnt ⊢ <;> omega
end Valley


section Peak
variable (F : Raw R S h true)

include c in
private theorem new_bounds (i : ℕ) :
    R.rowLen i ≤ newLen S F.val i ∧ newLen S F.val (i+1) ≤ R.rowLen i := by
  have hc := c i
  have ht : R.rowLen i = S.rowLen i + 1 → i ∈ F.val := F.property.2.2 i
  have hb : i+1 ∈ F.val → S.rowLen (i+1) < R.rowLen i := F.property.2.1 (i+1)
  unfold newLen
  constructor
  · split
    next => omega
    next m => have := mt ht m; omega
  · split
    next m => have := hb m; omega
    next => omega

include c in
private theorem new_anti : Antitone (newLen S F.val) :=
  antitone_nat_of_succ_le fun i => (new_bounds c F i).2.trans (new_bounds c F i).1

private def upperDiagram := rowsShape (newLen S F.val) (new_anti c F) (R.card + S.card + 1)

private theorem upper_len (i : ℕ) :
    (upperDiagram c F).rowLen i = newLen S F.val i := by
  apply rowsShape_len
  exact Nat.eq_zero_of_le_zero ((new_bounds c F (R.card + S.card)).2.trans_eq (padded R S).1)

def toPeak : Peak R S h := by
  refine ⟨upperDiagram c F, horizontal_iff.mpr ?_, vertical_iff.mpr ?_, ?_⟩
  · intro i
    rw [upper_len,upper_len]
    exact new_bounds c F i
  · intro i
    rw [upper_len, newLen]
    split <;> omega
  · exact (new_count F.val F.property.2.1 (upper_len c F)).trans (congrArg (S.card + ·) F.property.1)

theorem peak_gap (i : ℕ) :
    (toPeak c F).val.rowLen i = S.rowLen i + if i ∈ F.val then 1 else 0 :=
  upper_len c F i

end Peak

/-- Select precisely the changed rows and include the star exactly
when the size difference leaves an unoccupied slot. -/
def valleySlots (K : Valley R S h) : Finset ℕ :=
  (Finset.range (R.card+S.card+1)).filter fun j =>
    Nat.casesOn j (R.card+1 = K.val.card + h) (fun i => K.val.rowLen i < R.rowLen i)

@[simp] theorem valleySlots_zero (K : Valley R S h) :
    0 ∈ valleySlots K ↔ R.card + 1 = K.val.card + h := by simp [valleySlots]

@[simp] theorem valleySlots_succ (K : Valley R S h) (i : ℕ) :
    i+1 ∈ valleySlots K ↔ K.val.rowLen i < R.rowLen i := by
  simp only [valleySlots, Finset.mem_filter, Finset.mem_range]
  refine and_iff_right_of_imp fun lt => ?_
  have act : Active R S (i+1) := ((horizontal_iff.mp K.property.2.1 i).2.trans_lt lt)
  exact Nat.lt_succ_of_le (active_bound act)

def fromValley (K : Valley R S h) : Raw R S h false := by
  have active (j) (m : j ∈ valleySlots K) : Active R S j := by
    cases j with
    | zero => trivial
    | succ i =>
      exact (horizontal_iff.mp K.property.2.1 i).2.trans_lt ((valleySlots_succ K i).mp m)
  refine ⟨valleySlots K,?_,active,?_⟩
  · have gap (i : ℕ) :
        R.rowLen i = K.val.rowLen i + if i+1 ∈ valleySlots K then 1 else 0 := by
      have := vertical_iff.mp K.property.1 i
      simp only [valleySlots_succ]
      split <;> omega
    have cnt := old_count _ active gap
    simp only [valleySlots_zero] at cnt
    have := K.property.2.2
    split_ifs at cnt <;> omega
  · intro i ht
    apply (valleySlots_succ K i).mpr
    have := horizontal_iff.mp K.property.2.1 i
    omega

def peakSlots (T : Peak R S h) : Finset ℕ :=
  (Finset.range (R.card+S.card+1)).filter fun j => S.rowLen j < T.val.rowLen j

private theorem peak_active (T : Peak R S h) (i : ℕ) (lt : S.rowLen i < T.val.rowLen i) :
    Active R S i := by
  cases i with
  | zero => trivial
  | succ j => exact lt.trans_le (horizontal_iff.mp T.property.1 j).2

@[simp] theorem peakSlots_mem (T : Peak R S h) (i : ℕ) :
    i ∈ peakSlots T ↔ S.rowLen i < T.val.rowLen i := by
  simp only [peakSlots, Finset.mem_filter, Finset.mem_range]
  exact and_iff_right_of_imp fun lt => Nat.lt_succ_of_le (active_bound (peak_active T i lt))

def fromPeak (T : Peak R S h) : Raw R S h true := by
  have active (j) (m : j ∈ peakSlots T) : Active R S j :=
    peak_active T j ((peakSlots_mem T j).mp m)
  refine ⟨peakSlots T,?_,active,?_⟩
  · have gap (i : ℕ) :
        T.val.rowLen i = S.rowLen i + if i ∈ peakSlots T then 1 else 0 := by
      have := vertical_iff.mp T.property.2.1 i
      simp only [peakSlots_mem]
      split <;> omega
    exact Nat.add_left_cancel ((new_count _ active gap).symm.trans T.property.2.2)
  · intro i ht
    apply (peakSlots_mem T i).mpr
    have := horizontal_iff.mp T.property.1 i
    omega


private theorem ext_rows {D E : YoungDiagram} (he : ∀ i, D.rowLen i = E.rowLen i) : D = E :=
  le_antisymm (contained.mpr fun i => (he i).le) (contained.mpr fun i => (he i).ge)

def valleyEquiv (h : ℕ) : Raw R S h false ≃ Valley R S h where
  toFun := toValley c
  invFun := fromValley
  left_inv F := by
    apply Subtype.ext
    change valleySlots (toValley c F) = F.val
    ext j
    cases j with
    | zero => exact (valleySlots_zero _).trans (valley_star c F).symm
    | succ i =>
      rw [valleySlots_succ]
      have gap := valley_gap c F i
      by_cases mem : i+1 ∈ F.val <;> simp [mem] at gap ⊢ <;> omega
  right_inv K := by
    apply Subtype.ext
    apply ext_rows
    intro i
    have g := valley_gap c (fromValley K) i
    have := vertical_iff.mp K.property.1 i
    change R.rowLen i = _ + (if i+1 ∈ valleySlots K then 1 else 0) at g
    simp only [valleySlots_succ] at g
    split_ifs at g <;> omega

def peakEquiv (h : ℕ) : Raw R S h true ≃ Peak R S h where
  toFun := toPeak c
  invFun := fromPeak
  left_inv F := by
    apply Subtype.ext
    change peakSlots (toPeak c F) = F.val
    ext i
    rw [peakSlots_mem, peak_gap]
    by_cases mem : i ∈ F.val <;> simp [mem]
  right_inv T := by
    apply Subtype.ext
    apply ext_rows
    intro i
    have := vertical_iff.mp T.property.2.1 i
    rw [peak_gap]
    change S.rowLen i + (if i ∈ peakSlots T then 1 else 0) = T.val.rowLen i
    simp only [peakSlots_mem]
    split <;> omega

/-- The logical input register is exactly the set of geometric valleys. -/
def incoming (h : ℕ) : (nodes c).table.normalized.In h ≃ Valley R S h :=
  (rawEquiv c false h).trans (valleyEquiv c h)

/-- The logical output register is exactly the set of geometric peaks. -/
def outgoing (h : ℕ) : (nodes c).table.normalized.Out h ≃ Peak R S h :=
  (rawEquiv c true h).trans (peakEquiv c h)

theorem incoming_star (P : (nodes c).table.normalized.In h) :
    (nodes c).interlaced.star ∈ P.val.val ↔ R.card + 1 = (incoming c h P).val.card + h :=
  (mem_unpack c false P (nodes c).interlaced.star).symm.trans (valley_star c _)

theorem incoming_row (P : (nodes c).table.normalized.In h)
    (a : (nodes c).Label) (i : ℕ) (ha : key c a = i+1) :
    a ∈ P.val.val ↔ (incoming c h P).val.rowLen i + 1 = R.rowLen i := by
  rw [← mem_unpack c false P a, ha]
  have g := valley_gap c (unpack c false P) i
  change _ ↔ (toValley c (unpack c false P)).val.rowLen i + 1 = _
  by_cases mem : i+1 ∈ (unpack c false P).val <;> simp [mem] at g ⊢ <;> omega

theorem outgoing_row (Q : (nodes c).table.normalized.Out h) (a : (nodes c).Label) :
    a ∈ Q.val.val ↔ (outgoing c h Q).val.rowLen (key c a) = S.rowLen (key c a) + 1 := by
  rw [← mem_unpack c true Q a]
  change _ ↔ (toPeak c (unpack c true Q)).val.rowLen (key c a) = _
  rw [peak_gap]
  by_cases mem : key c a ∈ (unpack c true Q).val <;> simp [mem]


/-- A single pair of boundaries and a fixed degree. The optional
decoration changes phases only, so both choices have identical labels. -/
def tile (h : ℕ) (v : Option (nodes c).table.normalized.Physical) : Tile :=
  ⟨R.card + S.card,h,nodes c,v⟩

def split (h : ℕ) (v : Option (nodes c).table.normalized.Physical) :
    Split (Valley R S h) (Peak R S h) where
  Sector := Unit
  tile _ := tile c h v
  incoming := (Equiv.sigmaEquivProdOfEquiv (fun _ : Unit => incoming c h)).trans
    (Equiv.uniqueProd _ _)
  outgoing := (Equiv.sigmaEquivProdOfEquiv (fun _ : Unit => outgoing c h)).trans
    (Equiv.uniqueProd _ _)

/-- A spectator determines the two exterior shapes, the degree, and
the orientation. Distinct spectators can share all three geometric data. -/
structure Sector where
  R : YoungDiagram
  S : YoungDiagram
  compatible : Compatible R S
  h : ℕ
  phase : Option (nodes compatible).table.normalized.Physical

def familySplit {ι : Type} (s : ι → Sector) :
    Split (Σ i, Valley (s i).R (s i).S (s i).h) (Σ i, Peak (s i).R (s i).S (s i).h) where
  Sector := ι
  tile i := tile (s i).compatible (s i).h (s i).phase
  incoming := Equiv.sigmaCongrRight fun i => incoming (s i).compatible (s i).h
  outgoing := Equiv.sigmaCongrRight fun i => outgoing (s i).compatible (s i).h

theorem split_recovery (h : ℕ) (v : Option (nodes c).table.normalized.Physical)
    (x : Valley R S h → ℂ) :
    (split c h v).back ((split c h v).layer x) = x :=
  (split c h v).left_inverse x

theorem split_surjective (h : ℕ) (v : Option (nodes c).table.normalized.Physical)
    (y : Peak R S h → ℂ) :
    (split c h v).layer ((split c h v).back y) = y :=
  (split c h v).right_inverse y

end Fourier.DiagramWindow
