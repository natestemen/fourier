import Fourier.StaircaseCauchyRowHeader

/-!
# Correctness of the merged arithmetic and scan

Padding requests read the largest key, and padding sources contribute
zero. Reindex the sorted-wire congruence by the actual record array
and take the final residue bit.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
open Port.Phase (oddBit)

theorem odd_rem (j : ℕ) : (oddBit j).toNat = j%2 := by
  rcases Nat.mod_two_eq_zero_or_one j with h|h <;> simp [oddBit,h]

theorem bit_of_congruence {b : Bool} {m : ℕ} (e : b.toNat ≡ m [MOD 2]) : b = oddBit m := by
  rw [Nat.ModEq,Nat.mod_eq_of_lt b.toNat_lt] at e
  unfold oddBit
  cases b <;> simp [← e]

theorem monotone (a : Plan) (T : Table a) (v : Bool) (o : ℕ) {q : ℕ}
    (h : q < 2^a.d) : charges T v o q ≤ charges T v o (2^a.d-1) := by
  refine Finset.sum_le_sum fun i _ => ?_
  split
  · next hi => rw [if_pos (by omega)]
  · exact Nat.zero_le _

namespace Rows
variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan}
    (w : (window c).Placement a) (v : Bool) (T : Table a) {o : ℕ}
    (hd : 0 < a.d)

def sums (a : Plan) (o : ℕ) (hd : 0 < a.d) : Compact.Sheet (bits a) (Room a) :=
  Scan.sheet (bank a o hd) (fun x => (labels a o hd).env.valid x false)
    (fun x => (labels a o hd).env.valid x true)

theorem at_query (fit : Fits R S a.d o) (h : Covers R S T) (i : Room a) :
    (sums a o hd).read (input c w v T) i =
      oddBit (charges T v o
        (Arithmetic.read (bank a o hd).tape ((bank a o hd).request i) (input c w v T))) := by
  let x := input c w v T
  apply bit_of_congruence
  refine (Scan.query (bank a o hd) x ((labels a o hd).env.valid x false)
    ((labels a o hd).env.valid x true) i).trans ?_
  unfold Nat.ModEq charges
  rw [Finset.sum_nat_mod,Finset.sum_nat_mod (f := fun j : Fin (2*a.K) =>
    if (T j).coord o ≤ _ then (T j).mass v else 0)]
  apply congrArg (· % 2)
  symm
  refine Fintype.sum_of_injective (extend a) (extend_inj a) _ _ ?_ ?_
  · intro j hj
    rw [unused hd x j hj]
    simp
  · intro j
    unfold x
    rw [source c w v T hd fit h,amount c w v T hd fit h,odd_rem]
    split <;> simp

theorem total (fit : Fits R S a.d o) (h : Covers R S T) :
    (sums a o hd).read (input c w v T) (endQuery a) =
      oddBit (charges T v o (2^a.d-1)) := by
  rw [at_query c w v T hd fit h,all_keys]

theorem value (fit : Fits R S a.d o) (h : Covers R S T) (i : Fin (2*a.K)) (q : ℕ)
    (hq : Compare.value (fun b : Fin a.d => input c w v T (coord a i b.castSucc)) = q) :
    (sums a o hd).read (input c w v T) (extend a i) =
      oddBit (charges T v o q) := by
  rw [at_query c w v T hd fit h,request,hq]

end Rows
end Cuts
end Fourier.Staircase.Cauchy
