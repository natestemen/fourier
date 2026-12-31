import Fourier.StaircaseCauchyMoveInput

/-!
# Grouping equal heights on the update tape

The sorted frame retains every entry. At the last occurrence of each
height the segmented adder holds its multiplicity after all changes.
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
open Comparator

theorem last_bucket {I : Type} {n : ℕ} (key : I → ℤ) (w : I → ℕ) (v : ℕ → I)
    (ord : Ordered key id v n) (i : Fin n)
    (stop : ∀ j : Fin n, key (v j) = key (v i) → j ≤ i) :
    (accum key w v (i.val+1)).2 =
      ∑ j : Fin n, if key (v j) = key (v i) then w (v j) else 0 := by
  let l := (Comparator.rows v n).take i.val
  let r := (Comparator.rows v n).drop (i.val+1)
  have hj : i.val < (Comparator.rows v n).length := by simpa only [Comparator.rows,List.length_ofFn] using i.isLt
  have e : Comparator.rows v n = l ++ v i :: r := by
    have d := List.take_append_drop i.val (Comparator.rows v n)
    rw [List.drop_eq_getElem_cons hj,show (Comparator.rows v n)[i.val] = v i by simp [Comparator.rows]] at d
    exact d.symm
  have h : (l ++ v i :: r).Pairwise (fun j k => key j ≤ key k) := by
    rw [←e,List.pairwise_iff_getElem]
    intro j k _ hk lt
    simpa [Comparator.rows] using ord j k lt (by simpa [Comparator.rows] using hk)
  have tail (a : I) (ha : a ∈ r) (he : key a = key (v i)) : w a = 0 := by
    obtain ⟨j,b,rfl⟩ := List.mem_iff_getElem.mp ha
    have lt : i.val + 1 + j < n := by simp [r,Comparator.rows] at b; omega
    simp only [r,Comparator.rows,List.getElem_drop,List.getElem_ofFn] at he
    exact False.elim ((show ¬ (⟨_,lt⟩ : Fin n) ≤ i by simp [Fin.le_def]; omega)
      (stop ⟨_,lt⟩ he))
  have q := Segmented.request key w l r (v i) h tail
  unfold Segmented.scan at q
  rw [List.getElem_scanl,←e,show l.length = i.val by simp [l,Comparator.rows],
      take_rows v i.isLt,fold_rows,Segmented.segment,Comparator.rows,List.map_ofFn,List.sum_ofFn] at q
  exact congrArg Prod.snd q

def keyField (a : Plan) : Fin a.d → Fin (a.d+a.d) := Fin.castAdd a.d
def payField (a : Plan) : Fin a.d → Fin (a.d+a.d) := Fin.natAdd a.d

def cost (a : Plan) := Arithmetic.Frame.forwardEnd (a.d+a.d) a.d
  (Comparator.sort (depth a) id) (scratch a)

def sorted (a : Plan) (hd : 0 < a.d) : Arithmetic.Frame (bits a) (cost a) (a.d+a.d) :=
  Arithmetic.Frame.forward (keyField a) (Comparator.sort (depth a) id) (raw a hd) (z a hd false)

def key (a : Plan) := Arithmetic.Frame.key (keyField a)

def ge (a : Plan) : scratch a ≤ cost a := Arithmetic.Frame.forward_ge _ _ _ _

theorem keeps (a : Plan) (hd : 0 < a.d) : Keeps (add a hd).program (sorted a hd).tape :=
  Arithmetic.Frame.forward_keeps (keyField a) _ (raw a hd) _

def perm (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) : Equiv.Perm (Lane a) :=
  Comparator.finiteRoute (key a) ((raw a hd).bits x) (Comparator.sort_support (depth a) id)

theorem run (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) :
    (sorted a hd).bits x = Comparator.run (key a) (Comparator.sort (depth a) id) ((raw a hd).bits x) :=
  Arithmetic.Frame.forward_action _ _ _ _ _ (z_read a hd x _)

theorem sorted_order (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) :
    Ordered (key a) id ((sorted a hd).bits x) (bins a) := by
  rw [run]
  exact Comparator.sort_sorted _ _ Function.injective_id _

theorem placed (a : Plan) (hd : 0 < a.d) (x : Bits (bits a)) (i : Lane a) :
    (sorted a hd).bits x i = (raw a hd).bits x (perm a hd x i) := by
  rw [run,Comparator.routed]
  rfl

def listed (a : Plan) (hd : 0 < a.d) (D : YoungDiagram) (A : ListAt a) (inc : ℕ) (P : Changes a) :=
  combined A P ∘ perm a hd (input a D A inc P)

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include ha hp small in
theorem key_eq (i : Lane a) :
    key a ((sorted a hd).bits (input a D A inc P) i) =
      ((listed a hd D A inc P i).height:ℤ) := by
  let u := perm a hd (input a D A inc P) i
  have e : (raw a hd).bits (input a D A inc P) u ∘ keyField a =
      (add a hd).program.values (input a D A inc P) ∘ field a hd u false := by
    funext j
    simp only [raw,Arithmetic.Frame.bits,keyField,Function.comp_apply,Fin.append_left]
  rw [placed,key,Arithmetic.Frame.key,e,field_read,Digit.binary_value _ _ (num_fit ha hp small u false)]
  rfl

include ha hp small in
theorem pay_eq (i : Lane a) :
    Arithmetic.Frame.payload (payField a) ((sorted a hd).bits (input a D A inc P) i) =
      (listed a hd D A inc P i).width := by
  let u := perm a hd (input a D A inc P) i
  have e : (raw a hd).bits (input a D A inc P) u ∘ payField a =
      (add a hd).program.values (input a D A inc P) ∘ field a hd u true := by
    funext j
    simp only [raw,Arithmetic.Frame.bits,payField,Function.comp_apply,Fin.append_right]
  rw [placed,Arithmetic.Frame.payload,e,field_read,Digit.binary_value _ _ (num_fit ha hp small u true)]
  rfl

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
