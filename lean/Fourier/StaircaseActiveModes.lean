import Fourier.StaircaseActiveHeights

/-!
# Selecting and ranking the local keys

For the input, take every drop of S together with zero. Keep k > 0
when S(k) < R(k−1) ≤ S(k−1). For the output, use the drops of R.
Both tests include the separate boundary case at zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move

variable {α : Type} {m n k l : ℕ} {X : Input α} {R S M : α → YoungDiagram}
    {A : α → Fin n → Run} {v : α → Fin k → ℕ}
    (H : Room X m) (U : Axes X m R) (V : Axes X m S)

def eligibleIn (K : X.Has v) :
    X.Has (fun a => retain (v a) (fun t => columnTest (R a) (S a) (t-1))) :=
  let z := X.zeros K.short
  K.scalar (V.query H K.pred) (U.query H K.pred.pred) (V.query H K.pred.pred) z
    (.choose .one .left (.choose .right .third
      (.choose .fourth .third .zero .left) .zero) .left) (by decide) _
    (by
      intro a i
      simp only [Formula.value,retain,columnTest]
      split_ifs <;> omega)
    (by
      intro a i
      rw [retain]
      split
      · exact K.fit a i
      · exact Nat.two_pow_pos _)

def eligibleOut (K : X.Has v) :
    X.Has (fun a => retain (v a) (fun t => rowTest (R a) (S a) (t-1))) :=
  let z := X.zeros K.short
  K.scalar (V.query H K.pred) (U.query H K.pred.pred) (U.query H K.pred) z
    (.choose .right .fourth .zero (.choose .one .left
      (.choose .right .third .left .zero) .left)) (by decide) _
    (by
      intro a i
      simp only [Formula.value,retain,rowTest]
      split_ifs <;> omega)
    (by
      intro a i
      rw [retain]
      split
      · exact K.fit a i
      · exact Nat.two_pow_pos _)

section
variable (c : ∀ a, Compatible (R a) (S a)) (pos : 0 < n) (more : n+1 ≤ X.cap)
    (short : l ≤ X.cap)

def columns (normal : ∀ a, Normal (S a) (A a))
    (cap : ∀ a, Fintype.card (WithTop (window (c a)).Y) ≤ l) :
    X.Has (fun a => Ordered.line (column (c a)) l) :=
  (eligibleIn H U V (V.slots H normal pos more)).compact _ short
    (fun a => compact_columns (c a) (normal a) (cap a))

def rows (normal : ∀ a, Normal (R a) (A a))
    (cap : ∀ a, Fintype.card (window (c a)).X ≤ l) :
    X.Has (fun a => Ordered.line (row (c a)) l) :=
  (eligibleOut H U V (U.slots H normal pos more)).compact _ short
    (fun a => compact_rows (c a) (normal a) (cap a))

end

def encodeIn (Y : Axes X m M) (K : X.Has v) (hit : α → Bool)
    (get : ∃ j, ∀ a, X.data a j = hit a) :
    X.Has (fun a i => (columnRule (R a) (M a) (hit a) (v a i)).toNat) :=
  let b := X.flags (fun a _ => hit a) K.short (fun _ => get)
  let z := X.zeros K.short
  K.scalar (Y.query H K.pred.pred) (U.query H K.pred.pred) b z
    (.choose .zero .left (.choose .one .left (.choose .right .third .one .zero)
      .fourth) .zero) (by decide) _
    (by
      intro a i
      by_cases zero : v a i = 0
      · simp [Formula.value,columnRule,zero]
      by_cases one : v a i = 1
      · simp [Formula.value,columnRule,one]
      simp only [Formula.value,columnRule,if_neg zero,if_neg one,if_pos (by omega : 0 < v a i),
        if_pos (by omega : 1 < v a i),test_bit,show v a i-1-1 = v a i-2 by omega])
    (fun _ _ => bool_lt X.big _)

def encodeOut (Y : Axes X m M) (K : X.Has v) :
    X.Has (fun a i => (rowRule (S a) (M a) (v a i)).toNat) :=
  let z := X.zeros K.short
  K.scalar (V.query H K.pred) (Y.query H K.pred) z z
    (.choose .zero .left (.choose .right .third .one .zero) .zero) (by decide) _
    (by
      intro a i
      simp only [Formula.value,rowRule,test_bit]
      split_ifs <;> omega)
    (fun _ _ => bool_lt X.big _)

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
