import Fourier.StaircaseActiveRestore

/-!
# Constructing short shape and mode arrays

All drops of a bounded diagram occur among the first square-root
indices and the first square-root column heights. A batched count of
larger heights suffices for any row query outside the short row axis.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT Budget DiagramWindow Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Finset

variable {m n k : ℕ} {D R S : YoungDiagram} {A : Fin n → Run}

theorem col_bound (D : YoungDiagram) (i : ℕ) : D.colLen i ≤ D.card := by
  rw [YoungDiagram.colLen_eq_card]
  exact card_le_card (filter_subset _ _)

theorem late_rows (fit : D.card ≤ m) (i : ℕ) (hi : ambient m ≤ i) :
    D.rowLen i = ∑ j : Fin (ambient m), if i < D.colLen j.val then 1 else 0 := by
  have le : D.rowLen i ≤ ambient m := by
    by_contra! far
    exact (one_small fit (YoungDiagram.mem_iff_lt_rowLen.mpr far)).elim hi.not_gt (lt_irrefl _)
  simp_rw [← cell_iff]
  rw [Fin.sum_univ_eq_sum_range (fun j => if j < D.rowLen i then (1 : ℕ) else 0),← sum_filter]
  have eq : (range (ambient m)).filter (fun j => j < D.rowLen i) = range (D.rowLen i) := by
    ext j
    simp only [mem_filter,mem_range]
    omega
  rw [eq,sum_const,card_range,smul_eq_mul,mul_one]

def candidates (m : ℕ) (D : YoungDiagram) : Fin (ambient m + ambient m) → ℕ :=
  Fin.append (fun i : Fin (ambient m) => i.val+1) (fun j : Fin (ambient m) => D.colLen j.val)

theorem find_drop (fit : D.card ≤ m) (live : Survives D k) :
    ∃ i, candidates m D i = k := by
  obtain ⟨pos,lt⟩ := live
  have h := Nat.sub_pos_iff_lt.mp lt
  have small := one_small fit (YoungDiagram.mem_iff_lt_rowLen.mpr h)
  rcases small with low | narrow
  · let i : Fin (ambient m) := ⟨k-1,low⟩
    exact ⟨i.castAdd _,(Fin.append_left _ _ i).trans (Nat.sub_add_cancel pos)⟩
  · let j : Fin (ambient m) := ⟨D.rowLen k,narrow⟩
    have lo := (cell_iff D (k-1) (D.rowLen k)).mp h
    have hi := mt (cell_iff D k (D.rowLen k)).mpr (lt_irrefl _)
    refine ⟨Fin.natAdd _ j,?_⟩
    rw [candidates,Fin.append_right]
    change D.colLen (D.rowLen k) = _
    omega

/-- Compaction sorts the distinct nonzero values and truncates only padding. -/
structure Compacts {n k : ℕ} (a : Fin n → ℕ) (b : Fin k → ℕ) : Prop where
  sorted : Antitone b
  once : ∀ i j, 0 < b i → b i = b j → i = j
  same : ∀ t, 0 < t → ((∃ i, a i = t) ↔ ∃ j, b j = t)

def retain (a : Fin n → ℕ) (f : ℕ → Prop) (i : Fin n) := if f (a i) then a i else 0

theorem compact {a : Fin n → ℕ} {b : Fin k → ℕ} {f : ℕ → Prop}
    (live : ∀ t, 0 < t → f t → ∃ i, a i = t) (ord : Ordered f b) :
    Compacts (retain a f) b where
  sorted := ord.sorted
  once := ord.once
  same t pos := by
    rw [ord.keys t pos]
    constructor
    · rintro ⟨i,h⟩
      rw [retain] at h
      split at h
      · exact h ▸ ‹_›
      · omega
    · intro f
      obtain ⟨i,rfl⟩ := live t pos f
      exact ⟨i,if_pos f⟩

theorem compact_drops (fit : D.card ≤ m) (normal : Normal D A) :
    Compacts (retain (candidates m D) (Survives D)) (fun i => (A i).height) :=
  compact (fun _ _ e => find_drop fit e) ⟨normal.sorted,normal.once,fun t pos =>
    ⟨fun ⟨i,e⟩ => e ▸ normal.sound i (e.symm ▸ pos),normal.find t⟩⟩

def modeSlots (A : Fin n → Run) :=
  Fin.cons (α := fun _ => ℕ) 1 (fun i => (A i).height+1)

theorem available (normal : Normal D A) (t : ℕ) (pos : 0 < t)
    (e : t-1 = 0 ∨ D.rowLen (t-1) < D.rowLen (t-1-1)) :
    ∃ i, modeSlots A i = t := by
  rcases e with zero | decrease
  · exact ⟨0,by rw [modeSlots,Fin.cons_zero];exact (by omega : 1 = t)⟩
  · have positive : 0 < t-1 := by
      by_contra! bad
      have eq := Nat.eq_zero_of_le_zero bad
      simp [eq] at decrease
    obtain ⟨j,u⟩ := normal.find (t-1) ⟨positive,Nat.sub_pos_of_lt decrease⟩
    exact ⟨j.succ,by rw [modeSlots,Fin.cons_succ,u];exact Nat.sub_add_cancel pos⟩

variable (c : Compatible R S)

theorem compact_columns (normal : Normal S A)
    (cap : Fintype.card (WithTop (window c).Y) ≤ k) :
    Compacts (retain (modeSlots A) (fun t => columnTest R S (t-1)))
      (Ordered.line (column c) k) := by
  refine compact (fun t pos h => available normal t pos ?_) (column_order c cap)
  exact h.imp_right (fun u => u.1.trans_le u.2)

theorem compact_rows (normal : Normal R A) (cap : Fintype.card (window c).X ≤ k) :
    Compacts (retain (modeSlots A) (fun t => rowTest R S (t-1)))
      (Ordered.line (row c) k) := by
  refine compact (fun t pos h => available normal t pos ?_) (row_order c cap)
  exact h.1.imp_right (fun u => h.2.trans_lt u)

variable {a : FiniteExterior.Plan} {B : ListAt a}

theorem area (h : Describes a D B) :
    D.card = ∑ j, (B j).height * (B j).width := by
  have r : D.card = ∑ i ∈ range D.card, D.rowLen i := by
    simp_rw [YoungDiagram.rowLen_eq_card]
    erw [show (∑ i ∈ range D.card, (D.cells.filter (fun x => x.1 = i)).card) =
      (D.cells.filter (fun x => x.1 ∈ range D.card)).card from
      sum_card_fiberwise_eq_card_filter D.cells _ Prod.fst]
    rw [filter_true_of_mem fun x hx => mem_range.mpr
      (Contents.Shape.cell_bounds (⟨D,rfl⟩ : Contents.Shape D.card) hx).1]
  conv => lhs;rw [r]
  simp_rw [h.rows]
  rw [sum_comm]
  refine sum_congr rfl fun j _ => ?_
  rw [← sum_filter]
  have eq : (range D.card).filter (fun i => i < (B j).height) = range (B j).height := by
    ext i
    simp only [mem_filter,mem_range]
    have := (h.small j).1
    omega
  rw [eq,sum_const,card_range,smul_eq_mul]

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
