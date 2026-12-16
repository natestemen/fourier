import Fourier.PrimaryPair

/-!
# Opposite-sign primary kernel

The physical run program has the same action as the required band
permutation. Before every ribbon operation both adjacent intervals
have the specified opposite characters. Only the true signed inputs
enter the proof.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Carrier.Circuit Layout Strip

variable {N a b z : ℕ} {P : Plan N} {X : Type} {D : Action N X} {v : X → ℂ}

theorem Pair.operands (p : Pair) (law : Law D) (fit : p.Fits N a)
    (sig : p.Signed D a v) {ms ns : List Move} {pre : List Slot} {x y : Slot}
    (call : p.ribbons = ms ++ ⟨pre,x,y⟩ :: ns) :
    let l := a + width p.weight pre
    let input := D (Secondary.run N p.weight a ms).perm v
    SignedAt D l (p.weight x) (p.sign false) input ∧
    SignedAt D (l+p.weight x) (p.weight y) (p.sign true) input := by
  have tr := p.ribbons_trace
  rw [call] at tr
  obtain ⟨part,tail⟩ := tr.split
  obtain ⟨r,eq⟩ := tail.head
  rw [eq] at part
  have nd := part.perm.nodup_iff.mp (p.unique false)
  have at_run (u : Slot) (mem : u ∈ pre ++ x :: y :: r) :=
    part.signedAt (p.unique false) fit law (part.perm.mem_iff.mpr mem)
      (p.entry_signed sig (part.perm.mem_iff.mpr mem))
  have hx := at_run x (by simp)
  have hy := at_run y (by simp)
  let l := a+width p.weight pre
  have left : Loc p.weight x 0 a (pre ++ x :: y :: r) l := by
    rw [loc_append];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  have right : Loc p.weight y 0 a (pre ++ x :: y :: r) (l+p.weight x) := by
    rw [loc_append];right;rw [Loc];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  have hm : (Move.mk pre x y) ∈ p.ribbons := by rw [call];simp
  obtain ⟨u,w⟩ := p.ribbons_pair hm
  have ex : x.side = false := (row_slots u).1
  have ey : y.side = true := (row_slots w).1
  rw [start_eq left nd,ex] at hx
  rw [start_eq right nd,ey] at hy
  exact ⟨hx,hy⟩

def pair (A : Saved P b) (m : Task b) (z : ℕ) : Pair where
  entries d := if d then rightWord A m z else leftWord A m z
  sign d := if d then (m.signs z).2 else (m.signs z).1

variable {A : Saved P b} {m : Task b}

theorem Words.pair_signed (h : Words D A m z v) :
    (pair A m z).Signed D (startAt A m) v := by
  intro d
  cases d
  · simp only [Pair.origin,pair,Bool.false_eq_true,if_false,Nat.add_zero,h.sums.1]
    exact h.first
  · simp only [Pair.origin,pair,Bool.false_eq_true,if_false,if_true,h.sums.1,h.sums.2]
    exact h.second

theorem Words.fit (h : Words D A m z v) (ok : Fits A m) : (pair A m z).Fits N (startAt A m) := by
  rw [Pair.Fits,Pair.input,width_append,Pair.total,Pair.total]
  simp only [pair,Bool.false_eq_true,if_false,if_true,h.sums.1,h.sums.2]
  exact ok

def mixed (A : Saved P b) (m : Task b) (z : ℕ) :=
  (pair A m z).program N (startAt A m)

theorem Words.mixed_perm (h : Words D A m z v) (ok : Fits A m) :
    (mixed A m z).perm = (exchange A m ok).perm := by
  rw [mixed,Pair.program_perm _ (h.fit ok),exchange,Benes.panelPlan_perm]
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Benes.panel_at,Benes.panel_at,Pair.total,Pair.total]
  simp only [pair,Bool.false_eq_true,if_false,if_true,h.sums.1,h.sums.2]

theorem Task.same_iff (m : Task b) (z : ℕ) :
    m.same z = true ↔ (m.signs z).1 = (m.signs z).2 := by
  letI : DecidableEq Orientation := instDecidableEqOrientation
  rw [Task.same,decide_eq_true_eq]

theorem mixed_count (h : Words D A m z v) (ok : Fits A m) (sch : Schedule b)
    (pos : 0 < z) (cut : b ≤ z^2) (opp : m.same z = false) :
    (mixed A m z).primitives ≤ (Reading.count b * (t b+1)*z)^2 := by
  have sizes := choice_bound (w b) z m.val.x.band m.val.y.band
  dsimp only at sizes
  split at sizes
  next eq =>
    have same := (m.same_iff z).mpr eq
    exact (by simp [opp] at same)
  next =>
    rw [mixed,Pair.primitives _ (h.fit ok),pow_two]
    simp only [pair,Bool.false_eq_true,if_false,if_true,leftWord,rightWord,word_length]
    exact Nat.mul_le_mul (mixed_budget sch _ _ pos cut sizes.1) (mixed_budget sch _ _ pos cut sizes.2)

end Fourier.Primary
