import Fourier.OpenLanePositions

/-!
# One pair of positions per booked cell

The rank identities give a unique physical edge per selected cell.
No endpoint is used twice. Both endpoints are inverse entries at
explicit run indices. This representation is unchanged by sorting
the old names.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
variable {g : Geometry} {r q i j m k : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

abbrev Hit := {c : Fin r × Fin q // booked x.bits (c.1.val,c.2.val) = 1}

def colEnd (p : Full g r q) (c : Hit x) :=
  g.rank c.val.2.val + image (p.2 c.val.2)⁻¹ (colLabel x c.val.1.val c.val.2.val)

def rowEnd (p : Full g r q) (c : Hit x) :=
  rowRank g c.val.1.val + image (p.1 c.val.1)⁻¹ (rowLabel x c.val.1.val c.val.2.val)

theorem full_row (b : Live s x) (hi : i < r) : rowLabel x i q = g.capacity (row i) := by
  have e (l : ℕ) (hl : l ≤ r) : g.boxCount b.val l q = rowRank g l := by
    have t := (rowRank_mono g hl).trans_eq (terminal_rank s x)
    rw [boxCount,← Finset.sum_filter]
    have he : ((Finset.range (g.rank q)).filter
        (fun t => wire b.val t < rowRank g l)).card = (Finset.range (rowRank g l)).card := by
      refine Finset.card_bij (fun u _ => wire b.val u) ?_
        (fun _ _ _ _ e => image_injective _ e) ?_
      · exact fun _ h => Finset.mem_range.mpr (Finset.mem_filter.mp h).2
      · intro a ha
        have h := Finset.mem_range.mp ha
        have p : preimage b.val a < g.rank q := by
          rw [g.rank_rest (Nat.zero_le q)]
          exact image_lt _ ((h.trans_le t).trans_eq (g.rank_rest (Nat.zero_le q)))
        exact ⟨preimage b.val a,Finset.mem_filter.mpr ⟨Finset.mem_range.mpr p,
          (wire_preimage b.val _).trans_lt h⟩,wire_preimage _ _⟩
    simp only [Finset.sum_const,smul_eq_mul,mul_one,he,Finset.card_range]
  rw [← row_index s x b hi le_rfl,stripCount,e _ hi,e _ hi.le,rowRank,Nat.add_sub_cancel_left]

theorem row_inside (b : Live s x) (c : Hit x) :
    rowLabel x c.val.1.val c.val.2.val < g.capacity (row c.val.1.val) := by
  have m : Monotone (rowLabel x c.val.1.val) :=
    monotone_nat_of_le_succ (fun j => by rw [row_next];exact Nat.le_add_right _ _)
  rw [← full_row s x b c.val.1.isLt]
  exact lt_of_lt_of_le (by rw [row_next,c.property];omega) (m c.val.2.isLt)

theorem col_inside (b : Live s x) (c : Hit x) :
    colLabel x c.val.1.val c.val.2.val < g.capacity (col c.val.2.val) := by
  have m : Monotone (fun i => colLabel x i c.val.2.val) :=
    monotone_nat_of_le_succ (fun i => by rw [col_next];exact Nat.le_add_right _ _)
  rw [← full_column s x b c.val.2.isLt]
  exact lt_of_lt_of_le (by dsimp; rw [col_next,c.property];omega) (m c.val.1.isLt)

structure Pin (b : Live s x) (c : Hit x) (t y : ℕ) : Prop where
  colLo : g.rank c.val.2.val ≤ t
  colHi : t < g.rank (c.val.2.val+1)
  rowLo : rowRank g c.val.1.val ≤ y
  rowHi : y < rowRank g (c.val.1.val+1)
  edge : wire b.val t = y

theorem Explains.pin {u : A s x} {p : Full g r q} (h : Explains s x u p) (c : Hit x) :
    Pin s x u.1 c (colEnd x p c) (rowEnd x p c) := by
  refine ⟨Nat.le_add_right _ _,?_,Nat.le_add_right _ _,?_,h.hit c.val.1 c.val.2 c.property⟩
  · exact Nat.add_lt_add_left (image_lt _ (col_inside s x u.1 c)) _
  · exact Nat.add_lt_add_left (image_lt _ (row_inside s x u.1 c)) _

theorem Pin.unique {b : Live s x} {c : Hit x} {t y t' y' : ℕ}
    (e : Pin s x b c t y) (e' : Pin s x b c t' y') : t = t' ∧ y = y' := by
  let i := c.val.1.val
  let j := c.val.2.val
  let F := fun t => rowRank g i ≤ wire b.val t ∧ wire b.val t < rowRank g (i+1)
  have he : ((Finset.Ico (g.rank j) (g.rank (j+1))).filter F).card = 1 := by
    have eq := (read_bit s x _ b.property c.val.1.isLt c.val.2.isLt).symm.trans c.property
    rw [strip_prefix,strip_prefix,← Finset.sum_range_add_sum_Ico _ (g.rank_mono (Nat.le_succ j)),
      Nat.add_sub_cancel_left,← Finset.sum_filter] at eq
    simpa [F,i,j] using eq
  have tEq := (Finset.card_le_one.mp he.le) t (Finset.mem_filter.mpr
    ⟨Finset.mem_Ico.mpr ⟨e.colLo,e.colHi⟩,by unfold F;rw [e.edge];exact ⟨e.rowLo,e.rowHi⟩⟩)
    t' (Finset.mem_filter.mpr ⟨Finset.mem_Ico.mpr ⟨e'.colLo,e'.colHi⟩,by
      unfold F; rw [e'.edge];exact ⟨e'.rowLo,e'.rowHi⟩⟩)
  exact ⟨tEq,e.edge.symm.trans ((congrArg (wire b.val) tEq).trans e'.edge)⟩

theorem Pin.linked {a b : Live s x} {c : Hit x} {t y : ℕ} {τ : (colors x).Names}
    (e : Pin s x b c t y) (link : Linked x τ a.val b.val) :
    Pin s x a c t y := by
  refine ⟨e.colLo,e.colHi,e.rowLo,e.rowHi,?_⟩
  change wire a.val = _ at link
  rw [link,Function.comp_apply,e.edge,image_ge]
  exact (length x (Nat.zero_le q)).symm.le.trans
    ((rowRank_mono g (Nat.zero_le c.val.1.val)).trans e.rowLo)


theorem Pin.edge_unique {b : Live s x} {c d : Hit x} {t y t' y' : ℕ}
    (e : Pin s x b c t y) (f : Pin s x b d t' y') (same : t = t') : c = d := by
  have he := e.edge.symm.trans ((congrArg (wire b.val) same).trans f.edge)
  apply Subtype.ext
  apply Prod.ext
  · rcases lt_trichotomy c.val.1 d.val.1 with lt|eq|lt
    · exact False.elim (((e.rowHi.trans_le (rowRank_mono g lt)).trans_le f.rowLo).ne he)
    · exact eq
    · exact False.elim (((f.rowHi.trans_le (rowRank_mono g lt)).trans_le e.rowLo).ne he.symm)
  · rcases lt_trichotomy c.val.2 d.val.2 with lt|eq|lt
    · exact False.elim (((e.colHi.trans_le (g.rank_mono lt)).trans_le f.colLo).ne same)
    · exact eq
    · exact False.elim (((f.colHi.trans_le (g.rank_mono lt)).trans_le e.colLo).ne same.symm)

theorem Pin.col_bound {b : Live s x} {c : Hit x} {t y : ℕ} (e : Pin s x b c t y) :
    g.left.card ≤ t ∧ t < g.rank q :=
  ⟨(g.rank_mono (Nat.zero_le c.val.2.val)).trans e.colLo,e.colHi.trans_le (g.rank_mono c.val.2.isLt)⟩

theorem Pin.row_bound {b : Live s x} {c : Hit x} {t y : ℕ} (e : Pin s x b c t y) :
    g.right.card ≤ y ∧ y < g.rank q :=
  ⟨(rowRank_mono g (Nat.zero_le c.val.1.val)).trans e.rowLo,
    e.rowHi.trans_le ((rowRank_mono g c.val.1.isLt).trans_eq (terminal_rank s x))⟩

def identity : (rowColors x).Names := fun _ => 1

def ends (b : Live s x) (c : Hit x) :=
  let p := allLanes s x (b,identity x)
  (colEnd x p c,rowEnd x p c)

theorem end_pin (b : Live s x) (c : Hit x) :
    Pin s x b c (ends s x b c).1 (ends s x b c).2 :=
  (realizes s x (b,identity x)).1.pin s x c

theorem ends_eq {a b : Live s x} {τ : (colors x).Names} (link : Linked x τ a.val b.val) :
    ends s x a = ends s x b := by
  funext c
  exact Prod.ext_iff.mpr ((end_pin s x a c).unique s x ((end_pin s x b c).linked s x link))

theorem ends_fit (b : Live s x) : Fintype.card (Hit x) ≤ g.rest q 0 := by
  have inside (c : Hit x) : (ends s x b c).1 - g.left.card < g.rest q 0 := by
    have h := (end_pin s x b c).col_bound s x
    change _ < g.rank q - g.left.card
    omega
  let f := fun c => (⟨_,inside c⟩ : Fin (g.rest q 0))
  have inj : Function.Injective f := by
    intro c d he
    have e : (ends s x b c).1 - g.left.card = (ends s x b d).1 - g.left.card := congrArg Fin.val he
    have hc := (end_pin s x b c).col_bound s x
    have hd := (end_pin s x b d).col_bound s x
    exact (end_pin s x b c).edge_unique s x (end_pin s x b d) (by omega)
  simpa using Fintype.card_le_of_injective f inj

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
