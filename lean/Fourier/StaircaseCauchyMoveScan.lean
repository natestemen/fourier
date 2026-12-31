import Fourier.StaircaseCauchyMoveSort

/-!
# Segmented addition for both directions of a strip step

Only the last lane at a given height is read. Its payload is the
new multiplicity, with all wraparound removed by the row bound.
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
namespace Move

def endAt (a : Plan) := Arithmetic.Frame.scanEnd (cost a) a.d a.d (bins a)

def scan (a : Plan) (hd : 0 < a.d) : Arithmetic.Frame (bits a) (endAt a) a.d :=
  (sorted a hd).totals (keyField a) (payField a) (lift (ge a) (z a hd false)) (bins a)

def scan_le (a : Plan) : cost a ≤ endAt a := Arithmetic.Frame.scan_ge _ _ _ _
theorem retain (a : Plan) (hd : 0 < a.d) :
    Keeps (sorted a hd).tape (scan a hd).tape := Arithmetic.Frame.totals_keeps _ _ _ _ _

def Last {n : ℕ} (u : Fin n → ℕ) (i : Fin n) := ∀ j, u j = u i → j ≤ i

def keys (a : Plan) (hd : 0 < a.d) (D : YoungDiagram) (A : ListAt a) (inc : ℕ) (P : Changes a) :=
  fun i => (listed a hd D A inc P i).height

abbrev Data (a : Plan) := Lane a × Bool × Fin a.d

def page (a : Plan) (hd : 0 < a.d) : Compact.Sheet (bits a) (Data a) :=
  let p := scan a hd
  let h := scan_le a
  let constant := lift (n := bits a) h ∘ lift (ge a) ∘ z a hd
  ⟨_, p.tape,
    ⟨fun t => if t.2.1 then p.reg t.1 t.2.2
      else lift h ((sorted a hd).reg t.1 (keyField a t.2.2)),
      constant, fun x b => ((retain a hd).use h x _).trans (((keeps a hd).use (ge a) x _).trans
        (z_read a hd x b))⟩⟩

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include ha hp small in
theorem key_order : Monotone (keys a hd D A inc P) := by
  intro i j le
  rcases le.eq_or_lt with e|lt
  · rw [e]
  unfold keys
  rw [← Int.ofNat_le,← key_eq hd ha hp small,← key_eq hd ha hp small]
  exact sorted_order a hd _ i j lt j.isLt

include ha hp small in
theorem key_read (i : Lane a) : Compare.value
    (fun j => (page a hd).read (input a D A inc P) (i,false,j)) = keys a hd D A inc P i := by
  let x := input a D A inc P
  have eq : (fun j => (page a hd).read x (i,false,j)) =
      (sorted a hd).bits x i ∘ keyField a :=
    funext fun j => (retain a hd).use (scan_le a) x ((sorted a hd).reg i (keyField a j))
  rw [eq]
  exact Int.ofNat_inj.mp (key_eq (inc := inc) hd ha hp small i)

include ha hp small endFit in
theorem payload_read (i : Lane a) (last : Last (keys a hd D A inc P) i)
    (pos : 0 < keys a hd D A inc P i) :
    Compare.value (fun j => (page a hd).read (input a D A inc P) (i,true,j)) =
      drop E (keys a hd D A inc P i) := by
  let x := input a D A inc P
  let p := sorted a hd
  let u := listed a hd D A inc P
  have off : p.tape.values x (lift (ge a) (z a hd false)) = false :=
    ((keeps a hd).use _ x _).trans (z_read a hd x false)
  have order := sorted_order a hd x
  have e := p.totals_correct (keyField a) (payField a) _ x off order i.isLt
  have l : ∀ j : Lane a, key a (p.bits x j) = key a (p.bits x i) → j ≤ i := by
    intro j eq
    unfold p x at eq
    rw [key_eq hd ha hp small,key_eq hd ha hp small,Int.ofNat_inj] at eq
    exact last j eq
  have t := last_bucket (key a) (Arithmetic.Frame.payload (payField a)) (p.bits x) order i l
  have r : (scan a hd).number x i ≡ bucket u (u i).height [MOD 2^a.d] := by
    refine e.trans ?_
    change (Comparator.accum (key a) (Arithmetic.Frame.payload (payField a)) (p.bits x) (i.val+1)).2 ≡ _ [MOD 2^a.d]
    rw [t]
    unfold Nat.ModEq bucket
    apply congrArg (· % _)
    refine Finset.sum_congr rfl fun j _ => ?_
    unfold p x u
    simp only [key_eq hd ha hp small,pay_eq hd ha hp small,Int.ofNat_inj]
  rw [Nat.ModEq,Nat.mod_eq_of_lt (show (scan a hd).number x i < _ from Compare.value_lt _)] at r
  exact r.trans (updated ha hp endFit (perm a hd x) pos)

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
