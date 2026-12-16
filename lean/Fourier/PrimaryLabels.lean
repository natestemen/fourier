import Fourier.PrimaryResolved

/-!
# Run records on an arbitrary interval of the tableau

Each physical position is labeled by the start of its signed piece.
Positions outside the two words keep their own singleton labels.
Thus the same three cuts align the labels and the physical positions.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Carrier.Circuit Equiv

def label : ℕ → List ℕ → ℕ → ℕ
  | _,[],i => i
  | a,k :: ks,i => if i < a then i else if i < a+k then a else label (a+k) ks i

variable {a n i j N : ℕ} {xs ys : List ℕ}

theorem label_le (a : ℕ) (xs : List ℕ) (i : ℕ) : label a xs i ≤ i := by
  induction xs generalizing a with
  | nil => exact le_rfl
  | cons k ks ih => rw [label];split_ifs <;> first | exact ih _ | omega

theorem label_lower (a : ℕ) (xs : List ℕ) (i : ℕ) : min a i ≤ label a xs i := by
  induction xs generalizing a with
  | nil => exact min_le_right _ _
  | cons k ks ih =>
    have := ih (a+k)
    rw [label]
    split_ifs <;> omega

theorem label_before (h : i < a) (xs : List ℕ) : label a xs i = i := by
  have := label_le a xs i
  have := label_lower a xs i
  omega

theorem label_after (h : a + xs.sum ≤ i) : label a xs i = i := by
  induction xs generalizing a with
  | nil => rfl
  | cons k ks ih =>
    rw [List.sum_cons] at h
    rw [label,if_neg (by omega),if_neg (by omega),ih (by omega)]

theorem label_mono (a : ℕ) (xs : List ℕ) : Monotone (label a xs) := by
  intro i j le
  induction xs generalizing a with
  | nil => exact le
  | cons k ks ih =>
    have t := ih (a+k)
    have := label_lower (a+k) ks j
    rw [label,label]
    split_ifs <;> omega

theorem label_append (a : ℕ) (xs ys : List ℕ) (i : ℕ) :
    label a (xs ++ ys) i = label a xs (label (a+xs.sum) ys i) := by
  induction xs generalizing a with
  | nil => rfl
  | cons k ks ih =>
    rw [List.cons_append,label,List.sum_cons,← Nat.add_assoc,label]
    by_cases hi : i < a+k
    · rw [label_before (by omega) ys]
      split_ifs <;> omega
    · have := label_lower (a+k+ks.sum) ys i
      rw [if_neg (by omega),if_neg hi,ih,if_neg (by omega),if_neg (by omega)]

def labels (N a : ℕ) (xs : List ℕ) (i : Fin N) : Fin N :=
  ⟨label a xs i.val,(label_le _ _ _).trans_lt i.isLt⟩

theorem monotone (N a : ℕ) (xs : List ℕ) : Monotone (labels N a xs) :=
  fun _ _ h => label_mono a xs h

theorem aligned (P : Plan N) (hx : xs.sum = P.x) (hy : ys.sum = P.y) :
    Aligned P P (labels N P.a (xs ++ ys)) := by
  have x : P.a + xs.sum = P.b := hx ▸ Nat.add_sub_of_le P.ab
  have y : P.b + ys.sum = P.c := hy ▸ Nat.add_sub_of_le P.bc
  have iff (i k : ℕ) (h : k ≤ label P.a (xs ++ ys) k) :
      label P.a (xs ++ ys) i < k ↔ i < k :=
    ⟨fun u => lt_of_not_ge fun v => u.not_ge (h.trans (label_mono _ _ v)),
      fun u => (label_le _ _ _).trans_lt u⟩
  refine ⟨fun i => iff i.val _ ?_,fun i => iff i.val _ ?_,fun i => iff i.val _ ?_⟩
  · simpa using label_lower P.a (xs ++ ys) P.a
  · rw [label_append,x]
    have e : label P.b ys P.b = P.b :=
      le_antisymm (label_le _ _ _) (by simpa using label_lower P.b ys P.b)
    rw [e,label_after x.le]
  · rw [label_after (by rw [List.sum_append,← Nat.add_assoc,x,y])]

variable {X : Type} {D : Action N X} {z : X → ℂ}

theorem positive_swap {l r : Fin N} (h : SignedAt D a n .horizontal z)
    (ll : a ≤ l.val) (lr : l.val < a+n) (rl : a ≤ r.val) (rr : r.val < a+n) :
    D (swap l r) z = z := by
  obtain ⟨fit,f⟩ := h
  let u : Fin n := ⟨l.val-a,by omega⟩
  let v : Fin n := ⟨r.val-a,by omega⟩
  have e : Benes.put a fit (swap u v) = swap l r := by
    rw [Benes.put_swap]
    exact congrArg₂ swap (Fin.ext (Nat.add_sub_of_le ll)) (Fin.ext (Nat.add_sub_of_le rl))
  rw [← e,f]
  simp [Strip.Orientation.character]

theorem Chain.positive (law : Law D) {b : ℕ} (h : Chain D .horizontal z a xs b)
    (l r : Fin N) (e : label a xs l.val = label a xs r.val) : D (swap l r) z = z := by
  induction h with
  | nil =>
    have eq : l = r := Fin.ext e
    rw [eq,swap_self];exact law.one _
  | @cons a n xs b f h ih =>
    have u := label_lower (a+n) xs l.val
    have v := label_lower (a+n) xs r.val
    rw [label,label] at e
    by_cases eq : l = r
    · rw [eq,swap_self];exact law.one _
    split_ifs at e <;> first | exact ih e | apply positive_swap f <;> omega

end Fourier.Primary
