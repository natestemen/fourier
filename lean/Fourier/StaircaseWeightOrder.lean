import Fourier.StaircaseWeightSchedule

/-!
# Chronological order of the two-region recursion

The two full-width undoings occur after the turn and before restoration.
In the exchange, the two active subwords are processed in sequence between
the middle turn and the final collection. A save, a turn and a restoration
are all an extraction followed by its adjoint, with local work in between.
-/

namespace Fourier.Staircase

/-- For a split into two lists the last slot on either side can be short.
The two sides always fit the single public budget for the exchange. -/
theorem two_sides {a b w : ℕ} (ha : a ≤ b) (hw : 0 < w) :
    a ≤ w * (a / w + 1) ∧ b-a ≤ w * ((b-a)/w + 1) ∧
      (a / w + 1) + ((b-a)/w + 1) ≤ b / w + 2 := by
  refine ⟨(Nat.lt_mul_div_succ a hw).le, (Nat.lt_mul_div_succ (b-a) hw).le, ?_⟩
  have h := Nat.add_div_le_add_div a (b-a) w
  rw [Nat.add_sub_of_le ha] at h
  omega

/-- First act on the tableau, then Fourier transform the group register.
After changing the name, uncompute in reverse order. -/
def pair (N v : ℕ) := (extraction N v).reverse ++ extraction N v

def batch (N w k : ℕ) := (List.range k).flatMap fun j => pair N (w / (j+1))

def fourierOrder (b k : ℕ) : List Call :=
  let w := b / M
  let s := 2 * (b/w + 1)
  let ends := copies s (pair (2*b) w)
  ends ++ copies s (batch (2*b) w k) ++ [⟨.perm,b,2*b⟩,⟨.perm,b,2*b⟩] ++ ends

def activeOrder (N b k : ℕ) : List Call :=
  let w := b / M
  let s := b/w + 2
  let ends := copies s (pair N w)
  let turns := copies s (batch N w k)
  ends ++ turns ++ turns ++ turns ++ ends

def exchangeOrder (N b k : ℕ) : List Call :=
  let w := b / M
  let s := b/w + 2
  let ends := copies s (pair N w)
  let turns := copies s (batch N w k)
  ends ++ turns ++ turns ++ activeOrder N b k ++ activeOrder N b k ++ turns ++ ends

private theorem count_copies (c : Call) (r : ℕ) (xs : List Call) :
    (copies r xs).count c = r * xs.count c := by
  induction r with
  | zero => simp [copies]
  | succ r ih =>
    rw [Nat.succ_mul,add_comm (r * _),← ih]
    simp only [copies,List.replicate_succ,List.flatten_cons,List.count_append]

private theorem count_pair (c : Call) (N v : ℕ) :
    (pair N v).count c = 2 * (extraction N v).count c := by
  rw [pair,List.count_append,List.count_reverse,two_mul]

private theorem count_batch (c : Call) (N w k : ℕ) :
    (batch N w k).count c = 2 * (rankPass N w k).count c := by
  induction k with
  | zero => simp [batch,rankPass]
  | succ k ih =>
    simp only [batch,rankPass,List.range_succ,List.flatMap_append,List.flatMap_singleton,
      List.count_append,count_pair] at ih ⊢
    rw [ih,mul_add]

theorem fourier_perm (b k : ℕ) : (fourierList b k).Perm (fourierOrder b k) := by
  apply List.perm_iff_count.mpr
  intro c
  simp only [fourierList, fourierOrder, block, List.count_append, count_copies,
    count_pair, count_batch]
  ring

theorem exchange_perm (N b k : ℕ) : (exchangeList N b k).Perm (exchangeOrder N b k) := by
  apply List.perm_iff_count.mpr
  intro c
  simp only [exchangeList, exchangeOrder, activeOrder, block, List.count_append,
    count_copies, count_pair, count_batch]
  ring

def orderedChildren (c : Call) : List Call :=
  if c.width < M then [] else
    match c.kind with
    | .fourier => fourierOrder c.width (ranks (c.width / M))
    | .perm => permList c.width c.ambient
    | .gather => gatherList c.width c.ambient
    | .exchange =>
      if c.width^8 ≤ c.ambient^3 then []
      else exchangeOrder c.ambient c.width (ranks (c.width / M))

theorem ordered_perm (c : Call) : (children c).Perm (orderedChildren c) := by
  simp only [children,orderedChildren]
  split
  · exact .refl _
  cases c.kind
  · exact fourier_perm _ _
  · exact .refl _
  · exact .refl _
  · simp only
    split
    · exact .refl _
    · exact exchange_perm _ _ _

theorem Call.ordered_budget {c : Call} (h : c.Valid) : c.Budget (orderedChildren c) :=
  (Call.children_budget h).reorder (ordered_perm c)

theorem Call.adjoint_budget {c : Call} (h : c.Valid) : c.Budget (orderedChildren c).reverse :=
  (Call.ordered_budget h).reorder (List.reverse_perm _).symm

theorem Call.ordered_induct {motive : Call → Prop}
    (step : ∀ c, c.Valid → (∀ d ∈ orderedChildren c, motive d) → motive c)
    {c : Call} (h : c.Valid) : motive c := by
  apply Call.induct _ h
  intro c hc ih
  exact step c hc (fun d hd => ih d ((ordered_perm c).mem_iff.mpr hd))

end Fourier.Staircase
