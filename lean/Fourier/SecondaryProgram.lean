import Fourier.SecondaryMotion

/-!
# A verified grouping program for a stable exchange

The result is pointwise equality of permutations on the ambient
word. It applies to all lengths that realize the two boundaries,
including an empty side and empty bands between nonempty bands.
-/

noncomputable section
namespace Fourier.Secondary
open Benes Young Young.Cut Young.Cut.Panel

variable {N a i k s j : ℕ} {w : Slot → ℕ} {xs ys : List Slot} {z : Slot} {ms : List Move}

theorem Loc.shift (h : Loc w z k a xs i) (b : ℕ) :
    Loc w z k (a+b) xs (i+b) := by
  induction xs generalizing a with
  | nil => contradiction
  | cons x xs ih =>
    rw [Loc] at h ⊢
    rcases h with ⟨rfl,e⟩|h
    · left;exact ⟨rfl,by omega⟩
    · right;rw [show a+b+w x = a+w x+b by omega];exact ih h

theorem Loc.drop {k' : ℕ} (h : Loc w z k (a+i) xs (i+k')) :
    Loc w z k a xs k' := by
  induction xs generalizing a with
  | nil => contradiction
  | cons x xs ih =>
    rw [Loc] at h ⊢
    rcases h with ⟨rfl,e⟩|h
    · left;exact ⟨rfl,by omega⟩
    · right;apply ih; rwa [show a+w x+i = a+i+w x by omega]

theorem Trace.exchange (t : Trace (xs ++ ys) ms (ys ++ xs))
    (nd : (ys ++ xs).Nodup) (fit : a + (width w xs + width w ys) ≤ N) :
    (run N w a ms).perm = put a fit (Young.Cut.exchange (width w xs) (width w ys)) := by
  have fit' : a + width w (xs ++ ys) ≤ N := by rwa [width_append]
  apply Equiv.ext
  intro i
  by_cases out : i.val < a ∨ a + (width w xs + width w ys) ≤ i.val
  · rw [put_outside _ _ _ out,t.outside fit' i (by rwa [width_append])]
  push Not at out
  obtain ⟨z,k,inside,h⟩ := locate (xs := xs ++ ys) (w := w) out.1 (by rw [width_append];exact out.2)
  apply Fin.ext
  apply (t.transport fit' i inside h).unique _ nd
  rw [loc_append] at h ⊢
  rw [panel_at,if_neg (by omega)]
  rcases h with h|h
  · have b := h.bounds inside
    rw [if_pos b.2]
    exact Or.inr (h.shift _)
  · have b := h.bounds inside
    rw [if_neg (by omega),if_pos out.2]
    left
    apply Loc.drop (i := width w xs)
    rwa [Nat.add_sub_of_le (by omega : width w xs ≤ i.val)]

def program (P : Plan N) (s j : ℕ) (w : Slot → ℕ) :=
  run N w P.a (moves (schedule s j))

structure Covers (P : Plan N) (s j : ℕ) (w : Slot → ℕ) : Prop where
  first : width w (slots false s j) = P.x
  second : width w (slots true s j) = P.y

variable {P : Plan N}

theorem Covers.exact (h : Covers P s j w) :
    (program P s j w).perm = P.perm := by
  have t : Trace (slots false s j ++ slots true s j) (moves (schedule s j))
      (slots true s j ++ slots false s j) := (sweep s j).trace
  have fit : P.a + (width w (slots false s j) + width w (slots true s j)) ≤ N := by
    rw [h.first,h.second]; exact width_fit P
  have e := t.exchange (unique true s j) fit
  apply e.trans
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [panel_at,Plan.at_slot,h.first,h.second]
  have := P.ab
  have := P.bc
  unfold Plan.x Plan.y
  split_ifs <;> omega

theorem Covers.certified (h : Covers P s j w) :
    let q := program P s j w
    q.Within P.a (P.x+P.y) ∧ q.Valid ∧ q.Scheduled ∧ q.calls = [] ∧
      q.primitives ≤ 2*j^2*s^2 := by
  have e : width w (initial false s j) = P.x + P.y := by
    change width w (slots false s j ++ slots true s j) = _
    rw [width_append,h.first,h.second]
  have v := (sweep s j).trace.valid (w := w) (a := P.a) (N := N) (by rw [e];exact width_fit P)
  rw [e] at v
  exact ⟨v.1,v.2.1,v.2.2.1,v.2.2.2.1,v.2.2.2.2.trans_le (move_bound s j)⟩

end Fourier.Secondary
