import Fourier.StaircaseSweepModes
import Fourier.StaircaseStripTableau

/-!
# A strip extension written into an ordinary tableau word

One reserved position per potential ordinary letter suffices. On
every nonzero Young column the old prefix is unchanged. In particular
the old and new tapes used below are independent of the intermediate
tableau which happens to appear in a sum.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Word
open CliffordT CliffordT.Synthesis Strip Contents Young Young.StripSeed Peel

def slots {m l h : ℕ} (room : m+l ≤ h) : Fin l ↪ Fin h where
  toFun i := ⟨m+i.val,by omega⟩
  inj' := fun _ _ e => Fin.ext (Nat.add_left_cancel (congrArg Fin.val e))

variable {h m n k l d b r : ℕ} {s : Orientation} {κ : Shape m} {ν : Shape n}
    {a : FiniteExterior.Plan}

def data (s : Orientation) (h d o : ℕ) (T : Tableau κ) : Tape.words h d := fun i =>
  if hi : i.val < m then
    Stock.raise d (code s (T.box ⟨i.val,hi⟩) + (o:ℤ)).toNat
  else fun _ => false

theorem free (T : Tableau κ) (o : ℕ) (room : m+l ≤ h) (j : Fin l) :
    data s h d o T (slots room j) = fun _ => false := by
  rw [data,dif_neg (show ¬(slots room j).val < m from Nat.not_lt.mpr (Nat.le_add_right m j.val))]

theorem update (len : n = m+k) (T : Tableau κ) (U : Tableau ν)
    (e : Extends T U) (o : ℕ) (room : m+l ≤ h) (le : k ≤ l) :
    Tape.write (Tape.take (slots room) le) (data s h d o T) (Diagram.suffix s len o U) =
      data s h d o U := by
  funext i
  by_cases hit : i ∈ Set.range (Tape.take (slots room) le)
  · obtain ⟨j,rfl⟩ := hit
    rw [Tape.written]
    have high : (Tape.take (slots room) le j).val < n := show m+j.val < n by omega
    rw [data,dif_pos high]
    rfl
  · rw [Tape.untouched _ _ _ hit]
    by_cases low : i.val < m
    · have hi : i.val < n := by omega
      rw [data,data,dif_pos low,dif_pos hi,e ⟨i.val,hi⟩ ⟨i.val,low⟩ rfl]
    · have high : ¬ i.val < n := by
        intro inside
        exact hit ⟨⟨i.val-m,by omega⟩,Fin.ext (Nat.add_sub_of_le (le_of_not_gt low))⟩
      rw [data,data,dif_neg low,dif_neg high]

def ket (D : Stock a r) (p : Bits b) (s : Orientation) (h o : ℕ) (T : Tableau κ) :=
  Tape.frame D p s (data s h a.d o T)

variable (v : Valid s κ.val ν.val) (len : n = m+k) (o : ℕ) (offset : ν.val.card ≤ o)
    (spare : r < a.K) (fits : o+ν.val.card+r < 2^a.d) (sized : Diagram.count s ν.val ≤ r)
    (p : Bits b) (room : m+l ≤ h) (le : k ≤ l)

include sized le in
theorem single (K : Routine) (T : Tableau κ) :
    let D := Diagram.stock v o offset a spare fits.le
    Tape.ideal a b r spare.le (slots room) (ket D p s h o T) =
      ∑ U : Tableau ν, (vector v len T U : ℂ) • ket D.exhausted p s h o U := by
  intro D
  refine (Diagram.tableau v len T o p (data s h a.d o T) offset spare fits sized
    (slots room) le (free T o room) K).trans ?_
  rw [Diagram.expanded]
  refine Finset.sum_congr rfl fun U _ => ?_
  by_cases nz : vector v len T U = 0
  · simp [nz]
  · rw [update len T U (vector_prefix v len T U nz)];rfl

end Fourier.Staircase.Sweep.Word
