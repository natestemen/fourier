import Fourier.StaircaseCauchyRunSort

/-!
# Splitting the cumulative word at each strict height drop

The two exact row lengths fit independently. Consequently their
packed sum has no carry from the first to the second field, and the
modular cumulative adder preserves every output bit on live records.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
open Rows (extend)

def digit (a : Plan) (j : Room a) : Word a.d (bits a+scanEnd a) :=
  lift (scan_ge a) ∘ (down a).reg j ∘ head a

def field (a : Plan) (i : Fin (2*a.K)) : Fin 4 → Word a.d (bits a+scanEnd a) :=
  ![digit a (lower a i), digit a (extend a i),
    (scan a).reg i ∘ Fin.castAdd a.d, (scan a).reg i ∘ Fin.natAdd a.d]

theorem pair_num {d x y : ℕ} (hx : x < 2^d) (hy : y < 2^d) :
    Compare.value (Ends.pair d x y) = x + 2^d*y := by
  have eq : Compare.value (Ends.pair d x y) = Compare.value (Digit.binary d x) +
      2^d * Compare.value (Digit.binary d y) := by
    simp only [Ends.pair,value_sum,Fin.sum_univ_add,Fin.append_left,
      Fin.append_right,Fin.val_castAdd,Fin.val_natAdd,pow_add,Finset.mul_sum,mul_assoc]
  rw [eq,Digit.binary_value _ _ hx,Digit.binary_value _ _ hy]

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B) {o : ℕ} (fit : Fits R S a.d o)
    (v : Bool)

def key (a : Plan) (v : Bool) (R S : YoungDiagram) (A B : ListAt a) :=
  line (R.card+S.card) A B (route a (input a v R S A B))

def common (a : Plan) (v : Bool) (R S : YoungDiagram) (A B : ListAt a) : Table a :=
  table (R.card+S.card) A B (route a (input a v R S A B))

include ha hb fit in
theorem profile_ok : Covers R S (common a v R S A B) :=
  valid ha hb (ordered ha hb fit v) fit

include ha hb fit in
theorem read_digit (i : Room a) :
    Arithmetic.read (scan a).tape (digit a i) (input a v R S A B) = key a v R S A B i := by
  rw [digit,(scan_kept a).read]
  exact Int.ofNat_inj.mp (value ha hb fit v i)

include ha hb fit in
theorem digit_code (i : Room a) :
    (scan a).tape.values (input a v R S A B) ∘ digit a i =
      Digit.binary a.d (key a v R S A B i) := by
  have eq := read_digit ha hb fit v i
  apply Digit.value_injective
  rw [Digit.binary_value _ _ (by rw [← eq]; exact Compare.value_lt _)]
  exact eq

include ha hb fit in
theorem counter (i : Fin (2*a.K))
    (on : key a v R S A B (lower a i) < key a v R S A B (extend a i)) :
    let t := common a v R S A B i
    (scan a).bits (input a v R S A B) i = Ends.pair a.d t.r t.s := by
  let t := common a v R S A B i
  have legal := (profile_ok ha hb fit v).bounded i
  have hq : t.r < 2^a.d ∧ t.s < 2^a.d := by
    have := fit.1
    have := fit.2
    unfold t
    omega
  let j := key a v R S A B (lower a i)
  have mem : In t j := (member _ _ _ _ _ _).mpr ⟨le_rfl,on⟩
  have rows := (profile_ok ha hb fit v).rows i j mem
  have eq := at_interval ha hb (ordered ha hb fit v) i j le_rfl on
  rw [rows.1,rows.2,← pair_num hq.1 hq.2] at eq
  have e := running ha hb fit v i
  rw [eq] at e
  apply Digit.value_injective
  exact Nat.ModEq.eq_of_lt_of_lt e (Compare.value_lt _) (Compare.value_lt _)

include ha hb fit in
theorem read_field (i : Fin (2*a.K))
    (on : key a v R S A B (lower a i) < key a v R S A B (extend a i)) (b : Fin 4) :
    (scan a).tape.values (input a v R S A B) ∘ field a i b =
      Digit.binary a.d (letter (common a v R S A B i) b) := by
  have lo : (common a v R S A B i).lo = key a v R S A B (lower a i) := by
    unfold common table key
    unfold key at on
    simp only [if_pos on]
  have hi : (common a v R S A B i).hi = key a v R S A B (extend a i) := by
    unfold common table key
    unfold key at on
    simp only [if_pos on]
  fin_cases b
  · exact (digit_code ha hb fit v _).trans (congrArg (Digit.binary _) lo.symm)
  · exact (digit_code ha hb fit v _).trans (congrArg (Digit.binary _) hi.symm)
  · funext j
    change (scan a).bits (input a v R S A B) i (j.castAdd a.d) = _
    rw [counter ha hb fit v i on,Ends.pair,Fin.append_left]
    rfl
  · funext j
    change (scan a).bits (input a v R S A B) i (Fin.natAdd a.d j) = _
    rw [counter ha hb fit v i on,Ends.pair,Fin.append_right]
    rfl

end Runs
end Cuts
end Fourier.Staircase.Cauchy
