import Fourier.DiagramWindow
import Fourier.StepChronology

/-!
# Moving horizontal boundaries in an opposite-sign window

A cut t is after the first t letters. At a crossing j the emitted
boundary is still at cut j and the old boundary is already at j+1.
The two chronology tests are equivalent to horizontal-strip legality at
all cuts. The mixed lists at a crossing can have a same-row tie only at
the current, simultaneous forced detour.
-/

noncomputable section
namespace Fourier.Boundary.Nodes
open scoped Classical

variable {n h : ℕ} {b : Nodes n}

/-- The selected orders before imposing chronological constraints.
The star, if present, is a separate value. Blocked coordinates are
forbidden and every forced coordinate occurs in both words. -/
structure Window (b : Nodes n) (h : ℕ) where
  q : Fin h → ℤ
  p : Fin h → Option ℤ
  iq : Function.Injective q
  ip : Function.Injective p
  output : ∀ j, q j ∈ b.activeX
  input : ∀ j y, p j = some y → y ∈ b.activeY
  forced : ∀ z ∈ b.forced, (∃ a, q a = z) ∧ ∃ c, p c = some z

namespace Window
variable (w : b.Window h)

/-- A forced output occurs no later than its input. A unit gap
forbids the output from occurring strictly before the input. -/
structure Chronology : Prop where
  match_le : ∀ a c, w.p c = some (w.q a) → a ≤ c
  unit_le : ∀ a c, w.p c = some (w.q a + 1) → c ≤ a

def Past (t : ℕ) (x : ℤ) := ∃ a : Fin h, a.val < t ∧ w.q a = x
def Remaining (t : ℕ) (y : ℤ) := ∃ c : Fin h, t ≤ c.val ∧ w.p c = some y

def X (t : ℕ) (r : Fin (n+1)) : ℤ := b.x r + if w.Past t (b.x r) then 1 else 0
def Y (t : ℕ) (i : Fin n) : ℤ := b.y i - if w.Remaining t (b.y i) then 1 else 0

/-- Row lengths at cut t. The extra padded output row is retained. -/
def emitted (t : ℕ) (r : Fin (n+1)) := w.X t r + r.val
def old (t : ℕ) (i : Fin n) := w.Y t i + i.val + 1

def Horizontal (t : ℕ) : Prop := ∀ i : Fin n,
  w.emitted t i.castSucc ≥ w.old t i ∧ w.old t i ≥ w.emitted t i.succ

theorem horizontal_iff (t : ℕ) :
    w.Horizontal t ↔ ∀ i : Fin n, w.Y t i < w.X t i.castSucc ∧ w.X t i.succ ≤ w.Y t i := by
  unfold Horizontal
  apply forall_congr'
  intro i
  simp only [old, emitted, Fin.val_castSucc, Fin.val_succ, Nat.cast_add, Nat.cast_one]
  omega

theorem past_selected (a : Fin h) (t : ℕ) : w.Past t (w.q a) ↔ a.val < t := by
  constructor
  · rintro ⟨j,hj,he⟩
    exact w.iq he ▸ hj
  · exact fun ha => ⟨a,ha,rfl⟩

theorem remaining_selected {c : Fin h} {y : ℤ} (hc : w.p c = some y) (t : ℕ) :
    w.Remaining t y ↔ t ≤ c.val := by
  constructor
  · rintro ⟨j,hj,he⟩
    exact w.ip (he.trans hc.symm) ▸ hj
  · exact fun hh => ⟨c,hh,hc⟩

theorem x_step (j : Fin h) (r : Fin (n+1)) :
    w.X (j.val+1) r = w.X j.val r + if w.q j = b.x r then 1 else 0 := by
  by_cases e : w.q j = b.x r
  · simp [X, ← e, past_selected]
  · have he : w.Past (j.val+1) (b.x r) ↔ w.Past j.val (b.x r) := by
      constructor
      · rintro ⟨a,ha,he⟩
        have : a ≠ j := fun h => e (h ▸ he)
        exact ⟨a,by omega,he⟩
      · rintro ⟨a,ha,he⟩
        exact ⟨a,by omega,he⟩
    simp [X, he, e]

theorem y_step (j : Fin h) (i : Fin n) :
    w.Y (j.val+1) i = w.Y j.val i + if w.p j = some (b.y i) then 1 else 0 := by
  by_cases e : w.p j = some (b.y i)
  · simp [Y, w.remaining_selected e, e]
  · have he : w.Remaining (j.val+1) (b.y i) ↔ w.Remaining j.val (b.y i) := by
      constructor
      · rintro ⟨c,hc,he⟩
        exact ⟨c,by omega,he⟩
      · rintro ⟨c,hc,he⟩
        have : c ≠ j := fun h => e (h ▸ he)
        exact ⟨c,by omega,he⟩
    simp [Y, he, e]

theorem emitted_step (j : Fin h) (r : Fin (n+1)) :
    w.emitted (j.val+1) r = w.emitted j.val r + if w.q j = b.x r then 1 else 0 := by
  rw [emitted, emitted, x_step, add_right_comm]

theorem old_step (j : Fin h) (i : Fin n) :
    w.old (j.val+1) i = w.old j.val i + if w.p j = some (b.y i) then 1 else 0 := by
  rw [old, old, y_step]
  omega

theorem blocked_fixed (i : Fin n) (e : b.x i.succ = b.y i) (t : ℕ) :
    w.X t i.succ = b.x i.succ ∧ w.Y t i = b.y i := by
  have hb := (b.mem_blocked _).mpr ⟨i,rfl,e⟩
  have hx : ¬ w.Past t (b.x i.succ) := by
    rintro ⟨a,_,ha⟩
    exact (Finset.mem_sdiff.mp (w.output a)).2 (by rw [ha,e]; exact hb)
  have hy : ¬ w.Remaining t (b.y i) := by
    rintro ⟨c,_,hc⟩
    exact (Finset.mem_sdiff.mp (w.input c _ hc)).2 hb
  simp [X,Y,hx,hy]

theorem horizontal (ok : w.Chronology) (t : ℕ) : w.Horizontal t := by
  rw [horizontal_iff]
  intro i
  constructor
  · have hu := b.upper i
    by_cases he : b.y i = b.x i.castSucc
    · obtain ⟨⟨a,ha⟩,⟨c,hc⟩⟩ := w.forced _ ((b.mem_forced _).mpr ⟨i,rfl,he.symm⟩)
      have hac := ok.match_le a c (by rw [ha,hc])
      unfold X Y
      rw [← he, ← ha, w.past_selected, ha, w.remaining_selected hc]
      split_ifs <;> omega
    · unfold X Y
      split_ifs <;> omega
  · have hl := b.lower i
    by_cases he : b.x i.succ = b.y i
    · rw [(w.blocked_fixed i he t).1, (w.blocked_fixed i he t).2]
      exact hl
    · unfold X Y
      split_ifs with hx hy <;> try omega
      obtain ⟨a,ha,ea⟩ := hx
      obtain ⟨c,hc,ec⟩ := hy
      by_contra bad
      have e : b.y i = b.x i.succ + 1 := by omega
      have hca := ok.unit_le a c (by rw [ea,ec,e])
      omega


theorem matched_row {a c : Fin h} (e : w.p c = some (w.q a)) :
    ∃ i : Fin n, b.y i = w.q a ∧ b.x i.castSucc = w.q a := by
  apply (b.mem_forced _).mp
  rw [← b.active_ties]
  exact Finset.mem_inter.mpr ⟨w.output a, w.input c _ e⟩

/-- If an active input is exactly one greater than an active output, the
output is on the next row. A blocked intervening row is impossible. -/
theorem unit_row {a c : Fin h} (e : w.p c = some (w.q a + 1)) :
    ∃ i : Fin n, b.y i = w.q a + 1 ∧ b.x i.succ = w.q a := by
  obtain ⟨hy, hn⟩ := Finset.mem_sdiff.mp (w.input c _ e)
  obtain ⟨i, hi⟩ := (b.mem_Y _).mp hy
  obtain ⟨r, hr⟩ := (b.mem_X _).mp (Finset.mem_sdiff.mp (w.output a)).1
  have hlt : b.x i.succ < b.y i :=
    lt_of_le_of_ne (b.lower i) fun he => hn ((b.mem_blocked _).mpr ⟨i, hi, he.trans hi⟩)
  have hu := b.upper i
  have hir : i.castSucc < r := b.xd.lt_iff_gt.mp (by omega)
  have hj : i.succ ≤ r := by simpa [Fin.le_def] using hir
  have hx := b.xd.antitone hj
  exact ⟨i, hi, by omega⟩

/-- Necessity as well as sufficiency. No path may pass through a cut
that violates either horizontal-strip inequality. -/
theorem chronology_iff :
    w.Chronology ↔ ∀ t : ℕ, t ≤ h → w.Horizontal t := by
  constructor
  · exact fun ok t _ => w.horizontal ok t
  intro good
  constructor
  · intro a c e
    obtain ⟨i, hi, hx⟩ := w.matched_row e
    have hh := ((w.horizontal_iff _).mp (good (c.val+1) c.isLt) i).1
    rw [X, Y, hi, hx, w.past_selected, w.remaining_selected e] at hh
    split_ifs at hh <;> omega
  · intro a c e
    obtain ⟨i, hi, hx⟩ := w.unit_row e
    have hh := ((w.horizontal_iff _).mp (good (a.val+1) a.isLt) i).2
    rw [X, Y, hi, hx, w.past_selected, w.remaining_selected e] at hh
    split_ifs at hh <;> omega

theorem emitted_antitone (ok : w.Chronology) (t : ℕ) : Antitone (w.emitted t) :=
  new_partition _ _ (w.horizontal ok t)

theorem old_antitone (ok : w.Chronology) (t : ℕ) : Antitone (w.old t) :=
  old_partition _ _ (w.horizontal ok t) (w.emitted_antitone ok t)

theorem X_strict (ok : w.Chronology) (t : ℕ) : StrictAnti (w.X t) := by
  intro i j hij
  have h := w.emitted_antitone ok t hij.le
  unfold emitted at h
  omega

theorem Y_strict (ok : w.Chronology) (t : ℕ) : StrictAnti (w.Y t) := by
  intro i j hij
  have h := w.old_antitone ok t hij.le
  unfold old at h
  omega

/-- The mixed lists for a local step interlace weakly. -/
theorem mixed (ok : w.Chronology) (j : Fin h) (i : Fin n) :
    w.Y (j.val+1) i ≤ w.X j.val i.castSucc ∧ w.X j.val i.succ ≤ w.Y (j.val+1) i := by
  constructor
  · have h := b.upper i
    unfold X Y
    split_ifs <;> omega
  · have h := ((w.horizontal_iff _).mp (w.horizontal ok j.val) i).2
    rw [w.y_step]
    split <;> omega

def localNodes (ok : w.Chronology) (j : Fin h) : Nodes n where
  x := w.X j.val
  y := w.Y (j.val+1)
  xd := w.X_strict ok _
  yd := w.Y_strict ok _
  upper i := (w.mixed ok j i).1
  lower i := (w.mixed ok j i).2

/-- A neighboring equality never consumes either current coordinate. -/
theorem neighboring_tie (ok : w.Chronology) (j : Fin h) (i : Fin n)
    (e : w.X j.val i.succ = w.Y (j.val+1) i) :
    w.q j ≠ b.x i.succ ∧ w.p j ≠ some (b.y i) := by
  have h₀ := ((w.horizontal_iff _).mp (w.horizontal ok j.val) i).2
  have h₁ := ((w.horizontal_iff _).mp (w.horizontal ok (j.val+1)) i).2
  rw [w.x_step] at h₁
  have h₂ := w.y_step j i
  constructor
  · intro he
    rw [if_pos he] at h₁
    omega
  · intro he
    rw [if_pos he] at h₂
    omega

/-- Same-row coincidence is exactly a simultaneous forced match. -/
theorem same_row (ok : w.Chronology) (j : Fin h) (i : Fin n) :
    w.Y (j.val+1) i = w.X j.val i.castSucc ↔
      b.y i = b.x i.castSucc ∧ w.q j = b.x i.castSucc ∧ w.p j = some (b.y i) := by
  have h₀ := ((w.horizontal_iff _).mp (w.horizontal ok j.val) i).1
  have h₁ := ((w.horizontal_iff _).mp (w.horizontal ok (j.val+1)) i).1
  rw [w.x_step] at h₁
  have h₂ := w.y_step j i
  constructor
  · intro he
    have h := b.upper i
    have eq : b.y i = b.x i.castSucc := by
      unfold Y X at he
      split_ifs at he <;> omega
    split_ifs at h₁ h₂ <;> first | omega | exact ⟨eq,by assumption,by assumption⟩
  · rintro ⟨e,hq,hp⟩
    rw [Y, X, w.remaining_selected hp, ← hq, w.past_selected]
    simp [e,hq]

/-- Detour occurs iff the old next shape is not contained in the emitted
prefix. In this case the same letter must be emitted with no choice. -/
theorem detour_iff (ok : w.Chronology) (j : Fin h) :
    (¬ ∀ i : Fin n, w.old (j.val+1) i ≤ w.emitted j.val i.castSucc) ↔
      w.p j = some (w.q j) := by
  constructor
  · intro bad
    push Not at bad
    obtain ⟨i, hi⟩ := bad
    have hl := (w.mixed ok j i).1
    simp only [old, emitted, Fin.val_castSucc] at hi
    obtain ⟨e, hq, hp⟩ := (w.same_row ok j i).mp (by omega)
    rw [hp, e, hq]
  · intro he good
    obtain ⟨i, hi, hx⟩ := w.matched_row he
    have ht := (w.same_row ok j i).mpr ⟨hi.trans hx.symm, hx.symm, by rw [hi,he]⟩
    have hh := good i
    simp only [old, emitted, Fin.val_castSucc] at hh
    omega


/-- The cut descriptions give the actual shifted lists. The current
output and current input have not moved in their respective mixed lists. -/
theorem selected_x (a : Fin h) (r : Fin (n+1)) (e : w.q a = b.x r) (j : Fin h) :
    w.X j.val r = w.q a + if a < j then 1 else 0 := by
  simp [X, ← e, past_selected]

theorem selected_y (c : Fin h) (i : Fin n) (e : w.p c = some (b.y i)) (j : Fin h) :
    w.Y (j.val+1) i = b.y i - if j < c then 1 else 0 := by
  simp [Y, w.remaining_selected e]

/-- On an active crossing there is no remaining forced coordinate. -/
theorem no_local_forced (ok : w.Chronology) (j : Fin h) (ne : w.p j ≠ some (w.q j)) :
    (w.localNodes ok j).forced = ∅ := by
  apply Finset.eq_empty_iff_forall_notMem.mpr
  intro z hz
  obtain ⟨i,hi,hx⟩ := ((w.localNodes ok j).mem_forced z).mp hz
  obtain ⟨e,hq,hp⟩ := (w.same_row ok j i).mp (hi.trans hx.symm)
  exact ne (by rw [hq,hp,e])

theorem active_output (ok : w.Chronology) (j : Fin h) :
    w.q j ∈ (w.localNodes ok j).activeX := by
  obtain ⟨r, hr⟩ := (b.mem_X _).mp (Finset.mem_sdiff.mp (w.output j)).1
  have hx : (w.localNodes ok j).x r = w.q j := by
    change w.X j.val r = _
    simp [w.selected_x j r hr.symm]
  refine Finset.mem_sdiff.mpr ⟨((w.localNodes ok j).mem_X _).mpr ⟨r,hx⟩, ?_⟩
  intro hz
  obtain ⟨i,hi,he⟩ := ((w.localNodes ok j).mem_blocked _).mp hz
  have hir := (w.localNodes ok j).xd.injective (he.trans hx.symm)
  exact (w.neighboring_tie ok j i (he.trans hi.symm)).1 (by rw [hir,hr])

theorem active_input (ok : w.Chronology) (j : Fin h) {y : ℤ} (e : w.p j = some y) :
    y ∈ (w.localNodes ok j).activeY := by
  obtain ⟨r, rfl⟩ := (b.mem_Y _).mp (Finset.mem_sdiff.mp (w.input j _ e)).1
  have hy : (w.localNodes ok j).y r = b.y r := by
    change w.Y (j.val+1) r = _
    simp [w.selected_y j r e]
  refine Finset.mem_sdiff.mpr ⟨((w.localNodes ok j).mem_Y _).mpr ⟨r,hy⟩, ?_⟩
  intro hz
  obtain ⟨i,hi,he⟩ := ((w.localNodes ok j).mem_blocked _).mp hz
  have hir := (w.localNodes ok j).yd.injective (hi.trans hy.symm)
  exact (w.neighboring_tie ok j i (he.trans hi.symm)).2 (by rw [hir,e])

/-- The only nonnegativity hypothesis needed for abstract contents.
For lists built from row lengths it is automatic. -/
def Padded (b : Nodes n) : Prop := 0 ≤ b.x (Fin.last n) + n

theorem emitted_nonneg (ok : w.Chronology) (pad : Padded b) (t : ℕ) (r : Fin (n+1)) :
    0 ≤ w.emitted t r := by
  apply le_trans _ (w.emitted_antitone ok t (Fin.le_last r))
  unfold Padded at pad
  simp only [emitted, X, Fin.val_last]
  split <;> omega

theorem old_nonneg (ok : w.Chronology) (pad : Padded b) (t : ℕ) (i : Fin n) :
    0 ≤ w.old t i := (w.emitted_nonneg ok pad t i.succ).trans (w.horizontal ok t i).2

private def diagram {m : ℕ} (f : Fin m → ℤ) (hf : Antitone f) : YoungDiagram :=
  YoungDiagram.ofRowLens (List.ofFn (fun i => (f i).toNat)) (by
    rw [List.sortedGE_iff_pairwise, List.pairwise_iff_getElem]
    intro i j hi hj hij
    simp only [List.getElem_ofFn]
    exact Int.toNat_le_toNat (hf (show (⟨i,_⟩ : Fin m) ≤ ⟨j,_⟩ from hij.le)))

private theorem diagram_len {m : ℕ} (f : Fin m → ℤ) (hf : Antitone f) (i : Fin m) :
    (diagram f hf).rowLen i.val = (f i).toNat := by
  unfold diagram
  rw [YoungDiagram.rowLen_ofRowLens (i := ⟨i.val, by simp⟩)]
  simp

private theorem diagram_tail {m : ℕ} (f : Fin m → ℤ) (hf : Antitone f)
    {i : ℕ} (hi : m ≤ i) : (diagram f hf).rowLen i = 0 := by
  by_contra! hn
  have hm : (i,0) ∈ diagram f hf := YoungDiagram.mem_iff_lt_rowLen.mpr (Nat.pos_of_ne_zero hn)
  obtain ⟨hlt,_⟩ := YoungDiagram.mem_ofRowLens.mp hm
  simp at hlt
  omega

def emittedShape (ok : w.Chronology) (t : ℕ) := diagram (w.emitted t) (w.emitted_antitone ok t)
def oldShape (ok : w.Chronology) (t : ℕ) := diagram (w.old t) (w.old_antitone ok t)

theorem old_tail (ok : w.Chronology) (t : ℕ) :
    (w.oldShape ok t).rowLen n = 0 := diagram_tail _ _ le_rfl

theorem emitted_tail (ok : w.Chronology) (t : ℕ) :
    (w.emittedShape ok t).rowLen (n+1) = 0 := diagram_tail _ _ le_rfl

theorem emitted_len (ok : w.Chronology) (pad : Padded b) (t : ℕ) (r : Fin (n+1)) :
    ((w.emittedShape ok t).rowLen r.val : ℤ) = w.emitted t r := by
  rw [emittedShape, diagram_len, Int.toNat_of_nonneg (w.emitted_nonneg ok pad _ _)]

theorem old_len (ok : w.Chronology) (pad : Padded b) (t : ℕ) (i : Fin n) :
    ((w.oldShape ok t).rowLen i.val : ℤ) = w.old t i := by
  rw [oldShape, diagram_len, Int.toNat_of_nonneg (w.old_nonneg ok pad _ _)]


/-- The two reconstructed Young diagrams differ by a horizontal strip
at every cut. This includes both endpoints and a star-only window. -/
theorem geometric_horizontal (ok : w.Chronology) (t : ℕ) :
    DiagramWindow.Horizontal (w.oldShape ok t) (w.emittedShape ok t) := by
  apply DiagramWindow.horizontal_iff.mpr
  intro i
  by_cases hi : i < n
  · let u : Fin n := ⟨i,hi⟩
    obtain ⟨h₁,h₂⟩ := w.horizontal ok t u
    change (w.oldShape ok t).rowLen u.val ≤ (w.emittedShape ok t).rowLen u.castSucc.val ∧
      (w.emittedShape ok t).rowLen u.succ.val ≤ (w.oldShape ok t).rowLen u.val
    rw [oldShape, emittedShape, diagram_len, diagram_len, diagram_len]
    exact ⟨Int.toNat_le_toNat h₁, Int.toNat_le_toNat h₂⟩
  · rw [oldShape, emittedShape, diagram_tail _ _ (Nat.le_of_not_lt hi),
      diagram_tail _ _ (show n+1 ≤ i+1 by omega)]
    simp

theorem geometric_detour (ok : w.Chronology) (pad : Padded b) (j : Fin h) :
    ¬ w.oldShape ok (j.val+1) ≤ w.emittedShape ok j.val ↔ w.p j = some (w.q j) := by
  rw [← w.detour_iff ok, DiagramWindow.contained]
  apply not_congr
  constructor
  · intro incl i
    rw [← w.old_len ok pad, ← w.emitted_len ok pad]
    exact Nat.cast_le.mpr (incl i.val)
  · intro incl i
    by_cases hi : i < n
    · have he := incl ⟨i,hi⟩
      rw [← w.old_len ok pad, ← w.emitted_len ok pad] at he
      exact Nat.cast_le.mp he
    · rw [oldShape, diagram_tail _ _ (Nat.le_of_not_lt hi)]
      exact Nat.zero_le _

/-- With a contained old shape, the intermediate skew diagram is also
horizontal. The detour is the only alternative. -/
theorem active_horizontal (ok : w.Chronology) (pad : Padded b) (j : Fin h)
    (ne : w.p j ≠ some (w.q j)) :
    DiagramWindow.Horizontal (w.oldShape ok (j.val+1)) (w.emittedShape ok j.val) := by
  have incl := not_not.mp (mt (w.geometric_detour ok pad j).mp ne)
  apply DiagramWindow.horizontal_iff.mpr
  intro i
  refine ⟨DiagramWindow.contained.mp incl i, ?_⟩
  by_cases hi : i < n
  · let u : Fin n := ⟨i,hi⟩
    have hx := (w.horizontal ok j.val u).2
    have hy := w.old_step j u
    have hh : w.emitted j.val u.succ ≤ w.old (j.val+1) u := by split_ifs at hy <;> omega
    rw [← w.emitted_len ok pad, ← w.old_len ok pad] at hh
    exact Nat.cast_le.mp hh
  · rw [emittedShape, diagram_tail _ _ (show n+1 ≤ i+1 by omega)]
    exact Nat.zero_le _


section Selected

open Equiv Exterior Triangular

private def integerCol (a : b.Label) : Option ℤ :=
  Fin.cases none (fun i => some (b.y i)) (OrderDual.ofDual a).val

private theorem col_cast (a : b.Label) :
    Option.map (fun z : ℤ => (z : ℝ)) (integerCol (b := b) a) = b.table.p a := by
  change _ = b.rawCol (OrderDual.ofDual a).val
  unfold integerCol rawCol
  generalize (OrderDual.ofDual a).val = i
  cases i using Fin.cases <;> simp

private theorem col_iff (a : b.Label) (z : ℤ) :
    integerCol (b := b) a = some z ↔ b.table.p a = some (z : ℝ) := by
  rw [← col_cast]
  cases integerCol (b := b) a <;> simp

private theorem occurs {γ : Type} [LinearOrder γ] (B : Basis γ h) (τ : Perm (Fin h))
    {a : γ} (ha : a ∈ B.val) : ∃ i, reorder B τ i = a := by
  rw [← reorder_image B τ] at ha
  obtain ⟨i,_,hi⟩ := Finset.mem_image.mp ha
  exact ⟨i,hi⟩

variable (Q : b.table.normalized.Out h) (τ : Perm (Fin h))
  (P : b.table.normalized.In h) (σ : Perm (Fin h))

/-- The actual selected words of the residue stream. All set-membership
and forced-wire hypotheses follow from the logical label types. -/
def selected : b.Window h where
  q i := b.interlaced.z (reorder Q.val τ i)
  p i := integerCol (b := b) (reorder P.val σ i)
  iq := b.interlaced.distinct.comp (reorder_injective Q.val τ)
  ip := by
    intro i j he
    apply reorder_injective P.val σ
    apply b.interlaced.inputDistinct
    exact ((col_cast (b := b) _).symm.trans (congrArg
      (Option.map (fun z : ℤ => (z : ℝ))) he)).trans (col_cast _)
  output i := (b.active_rows _).mpr ⟨_, b.interlaced.output (reorder Q.val τ i)⟩
  input i y he := (b.active_cols _).mpr ⟨_, (col_iff _ _).mp he⟩
  forced z hz := by
    rw [← b.active_ties, Finset.mem_inter] at hz
    obtain ⟨x,hx⟩ := (b.active_rows z).mp hz.1
    obtain ⟨y,hy⟩ := (b.active_cols z).mp hz.2
    have tie : b.table.p y = some (b.table.q x) := by rw [hx,hy]
    obtain ⟨i,hi⟩ := occurs Q.val τ (Q.property x ⟨y,tie⟩)
    obtain ⟨j,hj⟩ := occurs P.val σ (P.property y ⟨x,tie⟩)
    refine ⟨⟨i,?_⟩,⟨j,?_⟩⟩
    · rw [hi]
      exact Int.cast_injective ((b.interlaced.output x).symm.trans hx : _ = (z : ℝ))
    · rw [hj]
      exact (col_iff _ _).mpr hy

theorem selected_q (a : Fin h) :
    ((selected Q τ P σ).q a : ℝ) = b.table.normalized.rows Q (τ a) :=
  (b.interlaced.output (reorder Q.val τ a)).symm

theorem selected_p (c : Fin h) (z : ℤ) :
    (selected Q τ P σ).p c = some z ↔ b.table.normalized.cols P (σ c) = some (z : ℝ) :=
  col_iff (b := b) (reorder P.val σ c) z

theorem selected_admissible :
    (selected Q τ P σ).Chronology ↔
      Admissible (b.table.normalized.rows Q ∘ τ) (b.table.normalized.cols P) σ := by
  have match_iff (a c : Fin h) : (selected Q τ P σ).p c = some ((selected Q τ P σ).q a) ↔
      b.table.normalized.cols P (σ c) = some ((b.table.normalized.rows Q ∘ τ) a) := by
    rw [selected_p, selected_q]
    rfl
  have unit_iff (a c : Fin h) :
      (selected Q τ P σ).p c = some ((selected Q τ P σ).q a + 1) ↔
      b.table.normalized.cols P (σ c) = some ((b.table.normalized.rows Q ∘ τ) a + 1) := by
    rw [selected_p, Int.cast_add, Int.cast_one, selected_q]
    rfl
  constructor
  · intro ok
    exact ⟨fun a c lt he => lt.not_ge (ok.match_le a c ((match_iff a c).mpr he)),
      fun a c lt he => lt.not_ge (ok.unit_le a c ((unit_iff a c).mpr he))⟩
  · intro ok
    exact ⟨fun a c he => le_of_not_gt fun hlt => ok.1 a c hlt ((match_iff a c).mp he),
      fun a c he => le_of_not_gt fun hlt => ok.2 a c hlt ((unit_iff a c).mp he)⟩

/-- The admissibility filter in the determinant sum is exactly the
horizontal-strip sweep test, also for a star or forced wires. -/
theorem admissible_iff_horizontal :
    Admissible (b.table.normalized.rows Q ∘ τ) (b.table.normalized.cols P) σ ↔
      ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t := by
  rw [← selected_admissible, chronology_iff]


open SignedWindow.Data

theorem clear_iff_horizontal :
    (∀ j, StepClear Q τ P σ j) ↔ ∀ t : ℕ, t ≤ h → (selected Q τ P σ).Horizontal t := by
  rw [← admissible_iff_stepClear, admissible_iff_horizontal]

/-- Every retained row, including spectators, has exactly the shifted
coordinate of the step table. -/
theorem stepOutput_eq (j : Fin h) (r : b.Label) :
    stepOutput Q τ j r =
      ((selected Q τ P σ).X j.val (OrderDual.ofDual r).val : ℝ) := by
  have h : (selected Q τ P σ).Past j.val (b.x (OrderDual.ofDual r).val) ↔
      ∃ a, a < j ∧ reorder Q.val τ a = r := by
    change (∃ a : Fin h, a.val < j.val ∧
        b.interlaced.z (reorder Q.val τ a) = b.interlaced.z r) ↔ _
    simp [b.interlaced.distinct.eq_iff]
  rw [stepOutput, X, h]
  split <;> simp [SignedWindow.Data.normalized, table]

/-- Ordinary columns, including all spectators. The index i is the
original row of the finite column. -/
theorem stepInput_eq (j : Fin h) (a : b.Label) (i : Fin n)
    (hi : (OrderDual.ofDual a).val = i.succ) :
    stepInput P σ j a = some ((selected Q τ P σ).Y (j.val+1) i : ℝ) := by
  have ha : b.table.p a = some (b.y i : ℝ) := by
    change b.rawCol (OrderDual.ofDual a).val = _
    rw [hi]
    rfl
  have h : (selected Q τ P σ).Remaining (j.val+1) (b.y i) ↔
      ∃ c, j < c ∧ reorder P.val σ c = a := by
    unfold Remaining
    apply exists_congr
    intro c
    rw [selected_p, ← ha]
    change _ ∧ b.table.p (reorder P.val σ c) = b.table.p a ↔ _
    simp [b.interlaced.inputDistinct.eq_iff]
  rw [stepInput, Y, h]
  change (if _ then (b.table.p a).map (· - 1) else b.table.p a) = _
  rw [ha]
  split <;> simp

theorem stepInput_star (j : Fin h) : stepInput P σ j b.interlaced.star = none := by
  unfold stepInput
  change (if _ then (b.table.p b.interlaced.star).map (· - 1)
    else b.table.p b.interlaced.star) = _
  rw [b.interlaced.isStar]
  split <;> rfl

/-- At a legal step, the actual row and column coordinates in the
dynamic particle matrix come from the emitted and old Young diagrams. -/
theorem geometric_stepOutput (ok : (selected Q τ P σ).Chronology) (pad : Padded b)
    (j : Fin h) (r : b.Label) :
    let i := (OrderDual.ofDual r).val.val
    (stepTable Q τ P σ j).q r =
      (((selected Q τ P σ).emittedShape ok j.val).rowLen i : ℝ) - i := by
  dsimp only
  rw [show (stepTable Q τ P σ j).q r = _ from stepOutput_eq Q τ P σ j r]
  have e := (selected Q τ P σ).emitted_len ok pad j.val (OrderDual.ofDual r).val
  rw [emitted] at e
  have f := congrArg (fun z : ℤ => (z : ℝ)) e
  push_cast at f
  exact (eq_sub_iff_add_eq.mpr f.symm)

theorem geometric_stepInput (ok : (selected Q τ P σ).Chronology) (pad : Padded b)
    (j : Fin h) (a : b.Label) (i : Fin n) (hi : (OrderDual.ofDual a).val = i.succ) :
    (stepTable Q τ P σ j).p a =
      some ((((selected Q τ P σ).oldShape ok (j.val+1)).rowLen i.val : ℝ) - i.val - 1) := by
  rw [show (stepTable Q τ P σ j).p a = _ from stepInput_eq Q τ P σ j a i hi]
  have e := (selected Q τ P σ).old_len ok pad (j.val+1) i
  rw [old] at e
  have f := congrArg (fun z : ℤ => (z : ℝ)) e
  push_cast at f
  rw [f]
  congr 1
  ring

end Selected


/-- An increment of one row is literally adjoining its next cell. -/
private theorem insert_row {m : ℕ} {f g : Fin m → ℤ} (hf : Antitone f) (hg : Antitone g)
    (r : Fin m) (hn : 0 ≤ f r) (he : ∀ i, g i = f i + if r = i then 1 else 0) :
    (diagram g hg).cells =
      insert (r.val,(f r).toNat) (diagram f hf).cells := by
  ext ⟨i,j⟩
  simp only [Finset.mem_insert, Prod.mk.injEq, YoungDiagram.mem_cells,
    YoungDiagram.mem_iff_lt_rowLen]
  by_cases hi : i < m
  · let u : Fin m := ⟨i,hi⟩
    change (j < (diagram g hg).rowLen u.val) ↔
      (u.val = r.val ∧ j = (f r).toNat) ∨ j < (diagram f hf).rowLen u.val
    rw [diagram_len, diagram_len, he]
    by_cases er : r = u
    · subst r
      rw [if_pos rfl]
      omega
    · rw [if_neg er]
      have hu : u.val ≠ r.val := fun e => er (Fin.ext e.symm)
      omega
  · rw [diagram_tail _ _ (Nat.le_of_not_lt hi), diagram_tail _ _ (Nat.le_of_not_lt hi)]
    omega

theorem emitted_insert (ok : w.Chronology) (pad : Padded b) (j : Fin h)
    (r : Fin (n+1)) (hr : w.q j = b.x r) :
    (w.emittedShape ok (j.val+1)).cells =
      insert (r.val,(w.emitted j.val r).toNat) (w.emittedShape ok j.val).cells := by
  apply insert_row _ _ r (w.emitted_nonneg ok pad _ _)
  intro i
  simp only [emitted_step, hr, b.xd.injective.eq_iff]

theorem old_insert (ok : w.Chronology) (pad : Padded b) (j : Fin h)
    (r : Fin n) (hr : w.p j = some (b.y r)) :
    (w.oldShape ok (j.val+1)).cells =
      insert (r.val,(w.old j.val r).toNat) (w.oldShape ok j.val).cells := by
  apply insert_row _ _ r (w.old_nonneg ok pad _ _)
  intro i
  simp only [old_step, hr, Option.some.injEq, b.yd.injective.eq_iff]

theorem star_unchanged (ok : w.Chronology) (j : Fin h) (e : w.p j = none) :
    w.oldShape ok (j.val+1) = w.oldShape ok j.val := by
  have he : w.old (j.val+1) = w.old j.val := by
    funext i
    simp [old_step,e]
  unfold oldShape
  congr 1

/-- The detour sends the very same box through, not just a box with
the same content. Both diagrams grow by that cell. -/
theorem detour_cell (ok : w.Chronology) (pad : Padded b) (j : Fin h)
    (bad : ¬ w.oldShape ok (j.val+1) ≤ w.emittedShape ok j.val) :
    ∃ c : ℕ × ℕ,
      c ∉ w.oldShape ok j.val ∧ c ∉ w.emittedShape ok j.val ∧
      (w.oldShape ok (j.val+1)).cells = insert c (w.oldShape ok j.val).cells ∧
      (w.emittedShape ok (j.val+1)).cells = insert c (w.emittedShape ok j.val).cells := by
  have he := (w.geometric_detour ok pad j).mp bad
  obtain ⟨i, hi, hx⟩ := w.matched_row he
  have hp : w.p j = some (b.y i) := by rw [hi,he]
  have ht := (w.same_row ok j i).mpr ⟨hi.trans hx.symm,hx.symm,hp⟩
  have hh : w.old j.val i = w.emitted j.val i.castSucc := by
    have hy := w.y_step j i
    rw [if_pos hp] at hy
    simp only [old, emitted, Fin.val_castSucc]
    omega
  refine ⟨(i.val,(w.old j.val i).toNat),?_,?_,w.old_insert ok pad j i hp,?_⟩
  · simp [YoungDiagram.mem_iff_lt_rowLen,oldShape,diagram_len]
  · change (i.castSucc.val,_) ∉ w.emittedShape ok j.val
    rw [hh, YoungDiagram.mem_iff_lt_rowLen, emittedShape, diagram_len]
    exact lt_irrefl _
  · rw [hh]
    exact w.emitted_insert ok pad j i.castSucc hx.symm




/-- Every segment of the emitted chain is vertical, since each selected
content is raised at most once. -/
theorem emitted_vertical (ok : w.Chronology) {s t : ℕ} (hst : s ≤ t) :
    DiagramWindow.Vertical (w.emittedShape ok s) (w.emittedShape ok t) := by
  apply DiagramWindow.vertical_iff.mpr
  intro i
  by_cases hi : i < n+1
  · let r : Fin (n+1) := ⟨i,hi⟩
    have hm : w.Past s (b.x r) → w.Past t (b.x r) := by
      rintro ⟨j,hj,he⟩
      exact ⟨j,hj.trans_le hst,he⟩
    change (w.emittedShape ok s).rowLen r.val ≤ (w.emittedShape ok t).rowLen r.val ∧
      (w.emittedShape ok t).rowLen r.val ≤ (w.emittedShape ok s).rowLen r.val + 1
    rw [emittedShape, emittedShape, diagram_len, diagram_len]
    unfold emitted X
    split_ifs <;> first | omega | contradiction | exact False.elim (by tauto)
  · rw [emittedShape, emittedShape, diagram_tail _ _ (Nat.le_of_not_lt hi),
      diagram_tail _ _ (Nat.le_of_not_lt hi)]
    simp

/-- The old chain is vertical as well, with equality at a star. -/
theorem old_vertical (ok : w.Chronology) {s t : ℕ} (hst : s ≤ t) :
    DiagramWindow.Vertical (w.oldShape ok s) (w.oldShape ok t) := by
  apply DiagramWindow.vertical_iff.mpr
  intro i
  by_cases hi : i < n
  · let r : Fin n := ⟨i,hi⟩
    have hm : w.Remaining t (b.y r) → w.Remaining s (b.y r) := by
      rintro ⟨j,hj,he⟩
      exact ⟨j,hst.trans hj,he⟩
    change (w.oldShape ok s).rowLen r.val ≤ (w.oldShape ok t).rowLen r.val ∧
      (w.oldShape ok t).rowLen r.val ≤ (w.oldShape ok s).rowLen r.val + 1
    rw [oldShape, oldShape, diagram_len, diagram_len]
    unfold old Y
    split_ifs <;> first | omega | contradiction | exact False.elim (by tauto)
  · rw [oldShape, oldShape, diagram_tail _ _ (Nat.le_of_not_lt hi),
      diagram_tail _ _ (Nat.le_of_not_lt hi)]
    simp

section GeometricEndpoints

open DiagramWindow

variable {R S : YoungDiagram} (c : Compatible R S)
  (v : (nodes c).Window h) (ok : v.Chronology)

theorem diagram_padded : Padded (nodes c) := by
  simp [Padded, nodes, ofRows]

private theorem same_lengths {A B : YoungDiagram} (he : ∀ i, A.rowLen i = B.rowLen i) :
    A = B := le_antisymm (contained.mpr (fun i => (he i).le))
      (contained.mpr (fun i => (he i).symm.le))

/-- The starting emitted diagram is the specified left boundary. -/
theorem emitted_initial : v.emittedShape ok 0 = S := by
  apply same_lengths
  intro i
  by_cases hi : i < R.card + S.card + 1
  · let r : Fin (R.card + S.card + 1) := ⟨i,hi⟩
    have he := v.emitted_len ok (diagram_padded c) 0 r
    have hp : ¬ v.Past 0 ((nodes c).x r) := by
      rintro ⟨a,ha,_⟩
      omega
    rw [emitted,X,if_neg hp] at he
    change ((v.emittedShape ok 0).rowLen i : ℤ) = (S.rowLen i : ℤ) - i + 0 + i at he
    omega
  · have hu := S.rowLen_anti _ _ (show R.card + S.card ≤ i by omega)
    rw [(padded R S).2] at hu
    rw [emittedShape, diagram_tail _ _ (Nat.le_of_not_lt hi)]
    omega

/-- Once every old input is consumed, its diagram is exactly the right
boundary, independently of the position of the star. -/
theorem old_final : v.oldShape ok h = R := by
  apply same_lengths
  intro i
  by_cases hi : i < R.card + S.card
  · let r : Fin (R.card + S.card) := ⟨i,hi⟩
    have he := v.old_len ok (diagram_padded c) h r
    have hp : ¬ v.Remaining h ((nodes c).y r) := by
      rintro ⟨a,ha,_⟩
      omega
    rw [old,Y,if_neg hp] at he
    change ((v.oldShape ok h).rowLen i : ℤ) = (R.rowLen i : ℤ) - i - 1 - 0 + i + 1 at he
    omega
  · have hu := R.rowLen_anti _ _ (show R.card + S.card ≤ i by omega)
    rw [(padded R S).1] at hu
    rw [oldShape, diagram_tail _ _ (Nat.le_of_not_lt hi)]
    omega

/-- All four boundary strips follow from the two chronological tests. -/
theorem four_strips :
    DiagramWindow.Vertical (v.oldShape ok 0) R ∧
    DiagramWindow.Horizontal (v.oldShape ok 0) S ∧
    DiagramWindow.Vertical S (v.emittedShape ok h) ∧
    DiagramWindow.Horizontal R (v.emittedShape ok h) := by
  have ho := v.old_vertical ok (Nat.zero_le h)
  have he := v.emitted_vertical ok (Nat.zero_le h)
  have h₀ := v.geometric_horizontal ok 0
  have h₁ := v.geometric_horizontal ok h
  rw [old_final c v ok] at ho h₁
  rw [emitted_initial c v ok] at he h₀
  exact ⟨ho,h₀,he,h₁⟩

end GeometricEndpoints
end Window
end Fourier.Boundary.Nodes
