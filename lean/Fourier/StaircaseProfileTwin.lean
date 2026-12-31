import Fourier.StaircaseProfileHeader

/-!
# Two signed permutation registers

The row and column preparations use the same workspace, including
the factoradic scratch register. The size fields and external tag
are unchanged by their joint ideal action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Boolean.Compare CliffordT.Synthesis Young Strip

variable {m h q : ℕ} {n : Bool → ℕ} {r : Bool → ℕ → ℕ}
    (k : Bool → ℕ → ℕ) (d : Bool → Orientation)

abbrev Twin (n : Bool → ℕ) :=
  Letters (k false) (n false) × Letters (k true) (n true)

def amplitude (z : Twin k n) := coeff (d false) (k false) _ z.1 * coeff (d true) (k true) _ z.2

namespace Pair

variable (P : Pair m h n r)

def header :=
  (P.bank false).set (k false) ((P.bank true).set (k true) (fun _ => blank _))

def pulse (K : Routine) (q p : ℕ) :=
  ((P.bank false).pulse (d false) K q p).thenDo ((P.bank true).pulse (d true) K q p)

def row (z : Letters (k false) (n false)) :=
  (P.bank false).written (k false) (d false) (fun _ => blank _) _ le_rfl z

def digits (z : Twin k n) :=
  (P.bank true).written (k true) (d true) (P.row k d z.1) _ le_rfl z.2

def beginAt (p : ℕ) (tag : Bits q) := state p (fun _ => blank _) (P.header k) tag

def endAt (p : ℕ) (tag : Bits q) (z : Twin k n) := state p (P.digits k d z) (P.header k) tag

theorem preserved (z : Letters (k false) (n false)) :
    (P.bank true).Clear (P.row k d z) := by
  intro i hi u
  apply Lane.outside
  rintro j hj ⟨v,e⟩
  exact P.apart _ _ hi hj _ _ e.symm

theorem col_sizes (fits : ∀ i < n true, k true i ≤ r true i) :
    (P.bank true).Sizes (k true) (P.header k) := by
  intro i hi
  have off : (P.bank true).index i hi ∉ Set.range (P.bank false).head := by
    rintro ⟨j,e⟩
    exact P.apart _ _ hi j.isLt _ _ e.symm
  rw [header,Lane.set,Function.extend_apply' _ _ _ off]
  exact (P.bank true).sizes _ fits _ i hi

theorem apply (fits : ∀ c i, i < n c → k c i ≤ r c i)
    (K : Routine) (p : ℕ) (tag : Bits q) :
    (P.pulse d K q p).exactOp (P.beginAt k p tag) =
      ∑ z : Twin k n, amplitude k d z • P.endAt k d p tag z := by
  erw [pulse,Pulse.step,beginAt,(P.bank false).apply _ _ _ _ (fun _ => blank _) _ _ (fun _ _ _ => rfl)
    ((P.bank false).sizes _ (fits false) _),map_sum,Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun u _ => ?_
  erw [map_smul,(P.bank true).apply _ _ _ _ _ _ _ (P.preserved k d u)
    (P.col_sizes k (fits true)),Finset.smul_sum]
  exact Finset.sum_congr rfl fun v _ => smul_smul _ _ _

end Pair
end Fourier.Staircase.Profile.Factor
