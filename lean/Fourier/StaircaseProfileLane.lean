import Fourier.StaircaseProfileBank
import Fourier.StaircaseProfileScatter
import Fourier.StaircaseProfileSeries

/-!
# A public sequence of independent signed permutations

The chronological word fixes its wires at the public line boundaries.
Each private length is read from the first size field of its line.
Unused digits are zero in the exact action.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor
open CliffordT CliffordT.Boolean.Compare CliffordT.Synthesis Young Strip
open RectangleSchedule.Geometry

structure Lane (m h n : ℕ) (r : ℕ → ℕ) extends Slots n h r where
  nonempty : ∀ i < n, 0 < r i
  cap : ∀ i < n, r i < 2^(m+2)

abbrev Letters (k : ℕ → ℕ) (n : ℕ) := (i : Fin n) → GroupN (k i.val)

def law (d : Orientation) (k : ℕ → ℕ) (n : ℕ) := Shuffle.family (fun i => Shuffle.perm d (k i)) n

def coeff (d : Orientation) (k : ℕ → ℕ) (n : ℕ) (z : Letters k n) := (law d k n).amp z

variable {m h q n j : ℕ} {r : ℕ → ℕ}
    (k : ℕ → ℕ) (d : Orientation)

def split (j : ℕ) : Letters k j × GroupN (k j) ≃ Letters k (j+1) :=
  (Shuffle.snoc (fun i => Shuffle.perm d (k i)) j).run.symm

theorem split_coeff (j : ℕ) (v : Letters k j) (g : GroupN (k j)) :
    coeff d k (j+1) (split k d j (v,g)) =
      coeff d k j v * (Shuffle.perm d (k j)).amp g :=
  Shuffle.Wiring.inv_product (Shuffle.snoc (fun i => Shuffle.perm d (k i)) j) _ _

theorem zero_coeff (v : Letters k 0) : coeff d k 0 v = 1 := by
  change (∏ i : Fin 0, (Shuffle.perm d (k i.val)).amp (v i)) = 1
  simp

namespace Lane
variable (L : Lane m h n r) (K : Routine) (q p : ℕ)

def index (i : ℕ) (hi : i < n) := L.part i hi ⟨0,L.nonempty i hi⟩

def line (i : ℕ) (hi : i < n) :=
  signed (board (L.part i hi) (L.index i hi) q (L.cap i hi).le) K p d

def pulse := all (L.line d K q p)

theorem cost :
    (L.pulse d K q p).gates.length ≤ (∑ i ∈ Finset.range n, r i) * unitCost K m p :=
  length_bound _ (r := r) (fun i hi => Factor.length _ _ _ _ (L.nonempty i hi))

theorem error :
    (L.pulse d K q p).err = (↑(∑ i ∈ Finset.range n, r i):ℝ) * tol p :=
  error_eq _ (r := r) (fun _ _ => Factor.err _ _ _ _)

variable {q} (w z : Fields m h) (tag : Bits q)

def written : ∀ j, j ≤ n → Letters k j → Fields m h
  | 0,_,_ => w
  | i+1,hi,x => update (L.part i hi) ((split k d i).symm x).2
      (written i (Nat.le_of_succ_le hi) ((split k d i).symm x).1)

theorem outside (hj : j ≤ n) (x : Letters k j) (a : Fin h)
    (off : ∀ i (hi : i < j), a ∉ Set.range (L.part i (hi.trans_le hj))) :
    L.written k d w j hj x a = w a := by
  induction j with
  | zero => rfl
  | succ i ih =>
    rw [written,update_away _ _ _ (off i (Nat.lt_succ_self _))]
    exact ih _ _ (fun u hu => off u (Nat.lt_succ_of_lt hu))

def Sizes := ∀ i (hi : i < n), value (z (L.index i hi)) = k i ∧ k i ≤ r i

theorem fresh (clear : L.Clear w) (hj : j < n) (x : Letters k j) (a : Fin (r j)) :
    L.written k d w j hj.le x (L.part j hj a) = blank _ := by
  apply (L.outside k d w hj.le x _ ?_).trans (clear j hj a)
  rintro i hi ⟨u,e⟩
  exact L.disjoint i j _ _ hi u a e

theorem partial_action (clear : L.Clear w) (sizes : L.Sizes k z) (hj : j ≤ n) :
    (series (L.line d K q p) j hj).exactOp (state p w z tag) =
      ∑ x : Letters k j, coeff d k j x • state p (L.written k d w j hj x) z tag := by
  induction j with
  | zero =>
    rw [series,Pulse.empty_at,Fintype.sum_unique,zero_coeff,one_smul]
    rfl
  | succ j ih =>
    rw [series,Pulse.step,ih,map_sum,
      ← Equiv.sum_comp (split k d j)
        (fun x => coeff d k (j+1) x • state p (L.written k d w (j+1) hj x) z tag),
      Fintype.sum_prod_type]
    refine Finset.sum_congr rfl fun x _ => ?_
    have e := sizes j hj
    rw [map_smul,line,issue _ _ _ _ _ _ K p d (L.fresh k d w clear hj x) e.1 e.2,Finset.smul_sum]
    refine Finset.sum_congr rfl fun g _ => ?_
    rw [smul_smul,split_coeff,written,Equiv.symm_apply_apply]

theorem apply (clear : L.Clear w) (sizes : L.Sizes k z) :
    (L.pulse d K q p).exactOp (state p w z tag) =
      ∑ x : Letters k n, coeff d k n x • state p (L.written k d w n le_rfl x) z tag :=
  L.partial_action k d K p w z tag clear sizes _

end Lane
end Fourier.Staircase.Profile.Factor
