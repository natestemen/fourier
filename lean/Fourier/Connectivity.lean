import Fourier.Contents
import Mathlib.Data.Matrix.Basic
import Mathlib.Logic.Relation

/-!
# Connectivity of the standard tableaux of one shape

To realize a prescribed prefix, locate its next cell in the current tableau
and move it left one place at a time. Any strict predecessor would already
belong to the fixed prefix, so each exchange preserves standardness.
-/

namespace Fourier.Contents.Tableau

open Relation

variable {n : ℕ} {μ : Shape n}

/-- An exchange of consecutive labels, with both tableaux standard. -/
def Adjacent (S T : Tableau μ) : Prop :=
  ∃ i j : Fin n, i.val + 1 = j.val ∧ ∀ k, T.box k = S.box (Equiv.swap i j k)

private theorem later_not_le (S : Tableau μ) {i j : Fin n} (hij : i < j) :
    ¬ S.box j ≤ S.box i := by
  intro h
  rcases h.eq_or_lt with he | hl
  · exact hij.ne (S.box_injective he).symm
  · exact hij.not_gt (S.property _ _ hl)

/-- Both tableaux are standard, so the exchanged cells are incomparable. -/
theorem swap_incomparable {S T : Tableau μ} {i j : Fin n} (hij : i < j)
    (h : ∀ k, T.box k = S.box (Equiv.swap i j k)) :
    ¬ S.box i ≤ S.box j ∧ ¬ S.box j ≤ S.box i := by
  have ht := T.later_not_le hij
  rw [h j, h i, Equiv.swap_apply_right, Equiv.swap_apply_left] at ht
  exact ⟨ht, S.later_not_le hij⟩

/-- In particular the axial distance on an exchange edge has magnitude
at least two, the strict inequality needed for nonzero Young coefficients. -/
theorem swap_content_gap {S T : Tableau μ} {i j : Fin n} (hij : i < j)
    (h : ∀ k, T.box k = S.box (Equiv.swap i j k)) :
    2 ≤ |S.content j - S.content i| := by
  have hc := swap_incomparable hij h
  simp only [Prod.le_def] at hc
  have hl := le_abs_self (S.content j - S.content i)
  have hr := neg_le_abs (S.content j - S.content i)
  unfold content at hl hr ⊢
  omega

/-- Real-valued form for the adjacent generator matrix. -/
theorem swap_gap {S T : Tableau μ} {i j : Fin n} (hij : i.val + 1 = j.val)
    (h : ∀ k, S.box k = T.box (Equiv.swap i j k)) :
    (eigen μ T j - eigen μ T i) ^ 2 ≠ 1 := by
  have hd := swap_content_gap (show i < j by omega) h
  intro he
  unfold eigen at he
  rcases sq_eq_one_iff.mp he with he | he
  · have hi : T.content j - T.content i = 1 := by exact_mod_cast he
    simp [hi] at hd
  · have hi : T.content j - T.content i = -1 := by exact_mod_cast he
    simp [hi] at hd

/-- An adjacent transposition only inverts the order of its own two labels. -/
private theorem swap_order {a b x y : Fin n} (hab : a.val + 1 = b.val)
    (hlt : Equiv.swap a b x < Equiv.swap a b y) (hne : ¬(x = b ∧ y = a)) : x < y := by
  simp only [Equiv.swap_apply_def] at hlt
  split_ifs at hlt <;> omega

/-- The original order prevents the right cell from being a predecessor
of the left. Ruling out the other comparison makes the swap admissible. -/
def exchange (S : Tableau μ) (a b : Fin n) (hab : a.val + 1 = b.val)
    (hn : ¬ S.box a < S.box b) : Tableau μ := by
  refine ⟨(Equiv.swap a b).trans S.val, ?_⟩
  intro x y h
  change S.box (Equiv.swap a b x) < S.box (Equiv.swap a b y) at h
  apply swap_order hab (S.property _ _ h)
  rintro ⟨rfl, rfl⟩
  simp only [Equiv.swap_apply_right, Equiv.swap_apply_left] at h
  exact hn h

theorem exchange_box (S : Tableau μ) (a b : Fin n) (hab : a.val + 1 = b.val)
    (hn : ¬ S.box a < S.box b) (k : Fin n) :
    (S.exchange a b hab hn).box k = S.box (Equiv.swap a b k) := rfl

private def Agree (S T : Tableau μ) (k : ℕ) : Prop :=
  ∀ i : Fin n, i.val < k → S.box i = T.box i

/-- Move the cell destined for position i from position j into place. -/
private theorem bubble (T : Tableau μ) (i j : Fin n) (S : Tableau μ)
    (hp : Agree S T i.val) (hj : S.box j = T.box i) :
    ∃ U, ReflTransGen Adjacent S U ∧ Agree U T (i.val + 1) := by
  induction j using WellFoundedLT.induction generalizing S with
  | ind j ih =>
    have hij : i ≤ j := by
      by_contra! h
      exact (ne_of_lt h) (T.box_injective ((hp j h).symm.trans hj))
    rcases hij.eq_or_lt with he | hlt
    · subst j
      refine ⟨S, .refl, ?_⟩
      intro k hk
      rcases (Nat.lt_succ_iff.mp hk).eq_or_lt with h | h
      · exact (congrArg S.box (Fin.ext h)).trans (hj.trans (congrArg T.box (Fin.ext h.symm)))
      · exact hp k h
    · let a : Fin n := ⟨j.val - 1, by omega⟩
      have ha : a.val + 1 = j.val := by dsimp [a]; omega
      have hn : ¬ S.box a < S.box j := by
        rw [hj]
        intro h
        obtain ⟨k, hk, he⟩ := T.earlier i h
        have := S.box_injective ((hp k hk).trans he)
        omega
      let R := S.exchange a j ha hn
      have edge : Adjacent S R := ⟨a, j, ha, fun _ => rfl⟩
      have hp' : Agree R T i.val := by
        intro k hk
        change S.box (Equiv.swap a j k) = _
        rw [Equiv.swap_apply_of_ne_of_ne (by omega) (by omega)]
        exact hp k hk
      have hj' : R.box a = T.box i := by
        change S.box (Equiv.swap a j a) = _
        rw [Equiv.swap_apply_left, hj]
      obtain ⟨U, path, hu⟩ := ih a (by omega) R hp' hj'
      exact ⟨U, path.head edge, hu⟩

/-- All standard tableaux of the same shape are related by admissible
adjacent exchanges, including the cases of zero or one cell. -/
theorem connected (S T : Tableau μ) : ReflTransGen Adjacent S T := by
  have extend (k : ℕ) (hk : k ≤ n) : ∃ U, ReflTransGen Adjacent S U ∧ Agree U T k := by
    induction k with
    | zero => exact ⟨S, .refl, fun _ h => (Nat.not_lt_zero _ h).elim⟩
    | succ k ih =>
      obtain ⟨U, path, hp⟩ := ih (by omega)
      let i : Fin n := ⟨k, hk⟩
      obtain ⟨j, hj⟩ := (U.mem_iff (T.box i)).mp (T.val i).property
      obtain ⟨V, step, hv⟩ := bubble T i j U hp hj
      exact ⟨V, path.trans step, hv⟩
  obtain ⟨U, path, hp⟩ := extend n le_rfl
  exact (ext fun k => hp k k.isLt) ▸ path

/-- Matrix support is connected as soon as it contains every admissible
adjacent exchange. This is the form used in the spectral criterion. -/
theorem support_connected {G : Type*} (A : G → Matrix (Tableau μ) (Tableau μ) ℝ)
    (h : ∀ S T, Adjacent S T → ∃ g, A g S T ≠ 0) (S T : Tableau μ) :
    ReflTransGen (fun a b => ∃ g, A g a b ≠ 0) S T := by
  induction connected S T with
  | refl => exact .refl
  | tail _ he ih => exact ih.tail (h _ _ he)

end Fourier.Contents.Tableau
