import Fourier.StaircaseWeights
import Fourier.StaircaseTreeChild

/-!
# Public recursion of the two-region transform

The block calls are grouped for accounting.  Permutations of this list can
put individual extractions and their adjoints in chronological order.  The
number of potential bands is determined solely by the public block width.
Widths below M and exchanges below the direct cutoff are leaves.
-/

namespace Fourier.Staircase

/-- Row indices are one-based.  There is one public band per possible
leading binary digit, including bands that happen to be empty. -/
def ranks (w : ℕ) := w.log2 + 1

theorem band_covered {w j : ℕ} (h : 2^j ≤ w) : j < ranks w := by
  have hw : 0 < w := (Nat.pow_pos (by decide : 0 < 2)).trans_le h
  exact Nat.lt_succ_of_le ((Nat.le_log2 hw.ne').mpr h)

theorem ranks_le {w : ℕ} (hw : 0 < w) : ranks w ≤ w := by
  exact (Nat.log2_lt hw.ne').mpr Nat.lt_two_pow_self

theorem positive_slot {w j : ℕ} (hw : 0 < w) (hj : j < ranks w) :
    0 < w / (j+1) := Nat.div_pos (hj.trans_le (ranks_le hw)) (by omega)

def permList (b N : ℕ) : List Call :=
  [⟨.gather,b,N⟩, ⟨.perm,(b+1)/2,N⟩, ⟨.perm,b/2,N⟩, ⟨.gather,b,N⟩]

def gatherList (b N : ℕ) : List Call :=
  let a := 2 * (b / 4)
  [⟨.gather,a,N⟩, ⟨.gather,b-a,N⟩, ⟨.exchange,a/2 + (b-a+1)/2,N⟩]

def children (c : Call) : List Call :=
  if c.width < M then [] else
    match c.kind with
    | .fourier => fourierList c.width (ranks (c.width / M))
    | .perm => permList c.width c.ambient
    | .gather => gatherList c.width c.ambient
    | .exchange =>
      if c.width^8 ≤ c.ambient^3 then []
      else exchangeList c.ambient c.width (ranks (c.width / M))

theorem perm_budget {b N : ℕ} (hb : 150 ≤ b) :
    (Call.mk .perm b N).Budget (permList b N) := by
  have r := Call.Budget.perm (b := b) (N := N) (x := (b+1)/2) (y := b/2)
    (by omega) (by omega) (by omega)
  exact r.reorder ((List.Perm.cons _ (List.Perm.swap _ _ _)).trans (List.Perm.swap _ _ _))

theorem gather_budget {b N : ℕ} (hb : 150 ≤ b) :
    (Call.mk .gather b N).Budget (gatherList b N) := by
  unfold gatherList
  exact .gather (by omega) (by omega) (by omega) (by omega)

theorem Call.children_budget {c : Call} (h : c.Valid) : c.Budget (children c) := by
  rcases c with ⟨k,b,N⟩
  simp only [children]
  split
  · exact .leaf _
  rename_i big
  have hb : M ≤ b := Nat.le_of_not_lt big
  have high : 150 ≤ b := (by decide : 150 ≤ M).trans hb
  cases k
  · exact .fourier hb
  · exact perm_budget high
  · exact gather_budget high
  · simp only
    split
    · exact .leaf _
    · exact .exchange hb h.2

private theorem copies_valid {xs : List Call} {d : Call} {r : ℕ}
    (m : d ∈ copies r xs) : d ∈ xs := by
  obtain ⟨ys,hys,hd⟩ := List.mem_flatten.mp m
  exact (List.mem_replicate.mp hys).2 ▸ hd

private theorem extraction_valid {N v : ℕ} {d : Call} (hv : 0 < v) (h : v ≤ N)
    (m : d ∈ extraction N v) : d.Valid := by
  simp only [extraction, List.mem_cons, List.not_mem_nil, or_false] at m
  rcases m with rfl | rfl
  · exact ⟨hv,le_rfl⟩
  · exact ⟨hv,h⟩

private theorem block_valid {N w turns : ℕ} {d : Call} (hw : 0 < w) (h : w ≤ N)
    (m : d ∈ block N w (ranks w) turns) : d.Valid := by
  rcases List.mem_append.mp m with m | m
  · exact extraction_valid hw h (copies_valid m)
  · obtain ⟨j,hj,hv⟩ := List.mem_flatMap.mp (copies_valid m)
    exact extraction_valid (positive_slot hw (List.mem_range.mp hj))
      ((Nat.div_le_self _ _).trans h) hv

theorem Call.children_valid {c d : Call} (h : c.Valid) (m : d ∈ children c) : d.Valid := by
  rcases c with ⟨k,b,N⟩
  simp only [children] at m
  split at m
  · simp at m
  rename_i big
  have hb : M ≤ b := Nat.le_of_not_lt big
  have high : 150 ≤ b := (by decide : 150 ≤ M).trans hb
  have wide : b ≤ N := h.2
  have hw : 0 < b / M := Nat.div_pos hb (by decide)
  have hwb := Nat.div_le_self b M
  cases k
  · rcases List.mem_append.mp m with m | m
    · exact block_valid hw (by omega : b / M ≤ 2*b) (copies_valid m)
    · simp only [List.mem_cons, List.not_mem_nil, or_false, or_self] at m
      subst d
      exact ⟨by change 1 ≤ b; omega,by change b ≤ 2*b; omega⟩
  · simp only [permList, List.mem_cons, List.not_mem_nil, or_false] at m
    rcases m with rfl | rfl | rfl | rfl <;> simp only [Call.Valid] <;> omega
  · simp only [gatherList, List.mem_cons, List.not_mem_nil, or_false] at m
    rcases m with rfl | rfl | rfl <;> simp only [Call.Valid] <;> omega
  · simp only at m
    split at m
    · simp at m
    · exact block_valid hw (hwb.trans wide) (copies_valid m)

/-- At fixed width the only edges are Fourier to permutation and
permutation to gather. -/
def Call.order (c : Call) : ℕ :=
  4 * c.width + match c.kind with
    | .exchange => 0
    | .gather => 1
    | .perm => 2
    | .fourier => 3

theorem Call.Child.decreases {c d : Call} (h : c.Child d) (hc : c.Valid) :
    d.order < c.order := by
  have hw := hc.1
  rcases h with h | ⟨hw', ⟨hf,hg⟩ | ⟨hf,hg⟩⟩
  · have hb : d.width < c.width := by omega
    unfold Call.order
    cases d.kind <;> cases c.kind <;> simp only <;> omega
  all_goals simp only [Call.order, hf, hg, hw']; omega

/-- Simultaneous induction over all public child occurrences. -/
theorem Call.induct {motive : Call → Prop}
    (step : ∀ c, c.Valid → (∀ d ∈ children c, motive d) → motive c)
    {c : Call} (h : c.Valid) : motive c := by
  apply step c h
  intro d hd
  exact Call.induct step (h := Call.children_valid h hd)
termination_by c.order
decreasing_by exact ((Call.children_budget h).child hd).decreases h

end Fourier.Staircase
