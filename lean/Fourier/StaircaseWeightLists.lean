import Fourier.StaircaseCall

/-!
# Public child lists for the two-region recursion

Each entry is one occurrence, including adjoints.  The lists group occurrences
for counting, then allow omissions and arbitrary execution order.  The number
of public ranks is arbitrary.  Ranks above the block width have capacity zero
and may be omitted, as may the action on an initial permutation.
-/

namespace Fourier.Staircase

/-- Both children of one use of index extraction or its adjoint. -/
def extraction (N v : ℕ) : List Call := [⟨.fourier, v, v⟩, ⟨.perm, v, N⟩]

def copies (r : ℕ) (xs : List Call) := (List.replicate r xs).flatten

/-- Public capacities are determined by the rank, independent of actual areas. -/
def rankPass (N w k : ℕ) : List Call :=
  (List.range k).flatMap fun j => extraction N (w / (j+1))

/-- Saving and restoring use four extractions.  Each turn uses a forward
and a backward pass over the ranks. -/
def block (N w k turns : ℕ) : List Call :=
  copies 4 (extraction N w) ++ copies (2 * turns) (rankPass N w k)

/-- Two axes and the two full-width undoings at the output. -/
def fourierList (b k : ℕ) : List Call :=
  let w := b / M
  copies (2 * (b / w + 1)) (block (2*b) w k 1) ++
    [⟨.perm, b, 2*b⟩, ⟨.perm, b, 2*b⟩]

/-- The primary exchange and the two on active subwords, each with two
separately padded lists. -/
def exchangeList (N b k : ℕ) : List Call :=
  let w := b / M
  copies (3 * (b / w + 2)) (block N w k 3)

/-- A local condition on the actual child list.  The two bisections allow
the rounding prescribed for the respective networks. -/
inductive Call.Budget : Call → List Call → Prop where
  | leaf (c) : Budget c []
  | fourier {b N k : ℕ} (big : M ≤ b) : Budget ⟨.fourier, b, N⟩ (fourierList b k)
  | exchange {b N k : ℕ} (big : M ≤ b) (wide : b ≤ N) :
      Budget ⟨.exchange, b, N⟩ (exchangeList N b k)
  | perm {b N x y : ℕ} (total : x + y = b) (left : 100*x ≤ 51*b) (right : 100*y ≤ 51*b) :
      Budget ⟨.perm, b, N⟩ [⟨.perm, x, N⟩, ⟨.perm, y, N⟩, ⟨.gather, b, N⟩, ⟨.gather, b, N⟩]
  | gather {b N x y v : ℕ} (total : x + y = b) (left : 100*x ≤ 51*b)
      (right : 100*y ≤ 51*b) (middle : 100*v ≤ 51*b) :
      Budget ⟨.gather, b, N⟩ [⟨.gather, x, N⟩, ⟨.gather, y, N⟩, ⟨.exchange, v, N⟩]
  | reorder {c xs ys} (rule : Budget c xs) (order : xs.Perm ys) : Budget c ys
  | omit {c xs ys} (rule : Budget c xs) (sub : ys.Sublist xs) : Budget c ys

end Fourier.Staircase
