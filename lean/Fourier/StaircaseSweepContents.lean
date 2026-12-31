import Fourier.StaircaseSweepChain

/-!
# Recovering a tableau from the signed content tape

A through position carries the translated content and a leading
presence bit. Both the tableau and its shape can be recovered even
if the tableau register has no separate shape tag.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Word
open CliffordT CliffordT.Boolean Strip Contents Young Young.StripSeed Peel

variable {m h d o b N p t : ℕ} {κ ν : Shape m} {s : Orientation}

def letter (s : Orientation) (o : ℕ) (T : Tableau κ) (i : Fin m) :=
  (code s (T.box i) + (o:ℤ)).toNat

theorem letter_bound (hm : m ≤ o) (T : Tableau κ) (i : Fin m) :
    code s (T.box i) + (o:ℤ) = (letter s o T i : ℤ) ∧ letter s o T i ≤ 2*o := by
  have e := Shape.cell_bounds κ (i := (T.box i).1) (j := (T.box i).2) (T.val i).property
  cases s <;> simp only [letter,code] <;> omega

theorem at_letter (T : Tableau κ) (i : Fin m) (small : m ≤ h) :
    data s h d o T (i.castLE small) = Stock.raise d (letter s o T i) := by
  rw [data,dif_pos (show (i.castLE small).val < m from i.isLt)]
  rfl

theorem same_letter (small : m ≤ h) (hm : m ≤ o) (cap : 2*o < 2^d)
    {T : Tableau κ} {U : Tableau ν} (same : data s h d o T = data s h d o U) (i : Fin m) :
    T.content i = U.content i := by
  have e := congrArg Compare.value (congrFun same (i.castLE small))
  have ht := letter_bound (s := s) hm T i
  have hu := letter_bound (s := s) hm U i
  rw [at_letter,at_letter,Stock.val (ht.2.trans_lt cap),Stock.val (hu.2.trans_lt cap)] at e
  have eq : code s (T.box i) = code s (U.box i) := by omega
  unfold Tableau.content
  cases s <;> simp only [code] at eq <;> omega

theorem data_inj (small : m ≤ h) (hm : m ≤ o) (cap : 2*o < 2^d) :
    Function.Injective (data s h d o (κ := κ)) := by
  intro T U e
  exact Tableau.ext (T.boxes_of_contents U (same_letter small hm cap e))

theorem index_inj (small : m ≤ h) (hm : m ≤ o) (cap : 2*o < 2^d) :
    Function.Injective (fun x : (Σ A : Shape m, Tableau A) => data s h d o x.2) := by
  rintro ⟨A,T⟩ ⟨B,U⟩ e
  have boxes := T.boxes_of_contents U (same_letter small hm cap e)
  have eq : A = B := by
    apply Subtype.ext
    apply YoungDiagram.ext
    apply Finset.ext
    intro j
    change j ∈ A.val ↔ j ∈ B.val
    rw [T.mem_iff,U.mem_iff,show T.box = U.box from funext boxes]
  subst B
  exact congrArg (Sigma.mk A) (Tableau.ext boxes)

theorem room (hb : b ≤ 2*N) :
    b+b+Nat.sqrt (2*b) < 2^(allocation N p t b).d := by
  have u := Nat.sqrt_le_self (2*b)
  simp only [allocation,sizeBits]
  rw [pow_add,pow_add]
  have := Fourier.Layout.ceilLog_cover (N+1)
  omega

theorem public_inj (small : m ≤ b) (hb : b ≤ 2*N) :
    Function.Injective (fun x : (Σ A : Shape m, Tableau A) => data s b (allocation N p t b).d b x.2) :=
  index_inj small small ((show 2*b ≤ b+b+Nat.sqrt (2*b) by omega).trans_lt (room hb))

end Fourier.Staircase.Sweep.Word
