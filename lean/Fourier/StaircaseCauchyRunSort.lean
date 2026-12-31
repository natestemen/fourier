import Fourier.StaircaseCauchyRunFrame

/-!
# A descending record stream and inclusive cumulative sums

Reverse the sorted wire references at no gate cost and use a single
segment to accumulate packed row multiplicities. The reference
permutation is determined by the comparator network itself.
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

def sortedEnd (a : Plan) := Arithmetic.Frame.forwardEnd (record a) a.d
  (Comparator.sort (Shared.height a) id) (2+5*a.d)

def sorted (a : Plan) : Arithmetic.Frame (bits a) (sortedEnd a) (record a) :=
  Arithmetic.Frame.forward (head a) (Comparator.sort (Shared.height a) id)
    (raw a) (lit a false)

theorem growth (a : Plan) : 2+5*a.d ≤ sortedEnd a := Arithmetic.Frame.forward_ge _ _ _ _

def down (a : Plan) : Arithmetic.Frame (bits a) (sortedEnd a) (record a) :=
  ⟨(sorted a).tape,fun j => if e : j < 2^Shared.height a then
    (sorted a).reg (Fin.rev ⟨j,e⟩) else (sorted a).reg 0⟩

def constant (a : Plan) (b : Bool) := lift (n := bits a) (growth a) (lit a b)

theorem constant_ok (a : Plan) (x : Bits (bits a)) (b : Bool) :
    (down a).tape.values x (constant a b) = b :=
  ((Arithmetic.Frame.forward_keeps (head a) (Comparator.sort (Shared.height a) id)
    (raw a) (lit a false)).use (growth a) x (lit a b)).trans (lit_ok _ _ _)

def route (a : Plan) (x : Bits (bits a)) : Perm a :=
  Fin.revPerm.trans (Comparator.finiteRoute (Arithmetic.Frame.key (head a))
    ((raw a).bits x) (Comparator.sort_support (Shared.height a) id))

theorem sorted_action (a : Plan) (x : Bits (bits a)) :
    (sorted a).bits x = Comparator.run (Arithmetic.Frame.key (head a))
      (Comparator.sort (Shared.height a) id) ((raw a).bits x) :=
  Arithmetic.Frame.forward_action _ _ _ _ _ (lit_ok a x _)

theorem reversed (a : Plan) (x : Bits (bits a)) (i : Room a) :
    (down a).bits x i = (sorted a).bits x (Fin.rev i) := by
  simp only [Arithmetic.Frame.bits,down,dif_pos i.isLt,Fin.eta]

theorem routed (a : Plan) (x : Bits (bits a)) (i : Room a) :
    (down a).bits x i = (raw a).bits x (route a x i) := by
  rw [reversed,sorted_action,Comparator.routed]
  rfl

def scanEnd (a : Plan) := Arithmetic.Frame.scanEnd (sortedEnd a) 0 (a.d+a.d)
  (2^Shared.height a)

def scan (a : Plan) : Arithmetic.Frame (bits a) (scanEnd a) (a.d+a.d) :=
  (down a).totals (d := 0) Fin.elim0 (tail a) (constant a false) _

theorem scan_ge (a : Plan) : sortedEnd a ≤ scanEnd a := Arithmetic.Frame.scan_ge _ _ _ _

theorem scan_kept (a : Plan) : Keeps (down a).tape (scan a).tape :=
  (down a).totals_keeps (d := 0) Fin.elim0 (tail a) (constant a false) _

variable {a : Plan} {R S : YoungDiagram} {A B : ListAt a}
    (ha : Describes a R A) (hb : Describes a S B) {o : ℕ} (fit : Fits R S a.d o)
    (v : Bool)

include ha hb fit in
theorem value (j : Room a) :
    Arithmetic.Frame.key (head a) ((down a).bits (input a v R S A B) j) =
      (line (R.card+S.card) A B (route a (input a v R S A B)) j : ℤ) := by
  rw [routed,raw_key ha hb fit v]
  rfl

include ha hb fit in
theorem ordered :
    Antitone (line (R.card+S.card) A B (route a (input a v R S A B))) := by
  let x := input a v R S A B
  have e : Comparator.Ordered (Arithmetic.Frame.key (head a)) id ((sorted a).bits x)
      (2^Shared.height a) := by
    rw [sorted_action]
    exact Comparator.sort_sorted _ _ Function.injective_id _
  intro i j le
  rcases le.eq_or_lt with eq|lt
  · rw [eq]
  rw [← Int.ofNat_le,← value ha hb fit v,← value ha hb fit v,reversed,reversed]
  exact e _ _ (Fin.rev_lt_rev.mpr lt) (Fin.rev i).isLt

include ha hb fit in
theorem running (i : Fin (2*a.K)) :
    (scan a).number (input a v R S A B) i ≡
      cumulative A B (route a (input a v R S A B)) i [MOD 2^(a.d+a.d)] := by
  let x := input a v R S A B
  have e : Arithmetic.Frame.key (w := record a) (d := 0) Fin.elim0 = fun _ => 0 := by
    funext _
    simp [Arithmetic.Frame.key,Compare.value]
  have ord : Comparator.Ordered (Arithmetic.Frame.key (w := record a) (d := 0) Fin.elim0)
      id ((down a).bits x) (2^Shared.height a) := by
    rw [e]
    exact fun _ _ _ _ => le_rfl
  have le : i.val < 2^Shared.height a := (Rows.extend a i).isLt
  have u := (down a).totals_correct (d := 0) Fin.elim0 (tail a) (constant a false)
    x (constant_ok _ _ _) ord le
  rw [e,Earlier.partialSum _ _ _ le] at u
  refine u.trans ?_
  dsimp only
  unfold Nat.ModEq cumulative
  apply congrArg (· % _)
  refine Finset.sum_congr rfl fun j _ => ?_
  unfold x
  rw [routed,raw_pay ha hb fit v]

end Runs
end Cuts
end Fourier.Staircase.Cauchy
