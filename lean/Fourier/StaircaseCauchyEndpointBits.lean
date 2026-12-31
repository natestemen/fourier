import Fourier.StaircaseCauchyEndpointArithmetic

/-!
# The unsorted arrays of free coordinates

A missing coordinate has all low bits zero and a high bit of one.
For the input, the high bit is valid even if the unused coordinate
arithmetic overflows. The special zero query is tested only for the
output. No explicit star coordinate is stored.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends
open Rows (Room endQuery)
open Compact.Form

abbrev Fields (a : Plan) := Bool × Room a × Fin (a.d+1)
def field_count (a : Plan) := 2 * (2^Shared.height a * (a.d+1))

def place (a : Plan) : Fields a ≃ Fin (field_count a) :=
  (Equiv.prodCongr finTwoEquiv.symm finProdFinEquiv).trans finProdFinEquiv

def keep (a : Plan) (b : Bool) (i : Room a) : Compact.Form (Point a) :=
  let on := Compact.Form.pin ((i,0),.inr true)
  if b then both on (plus (.lit true) (.pin ((i,1),.inr false)))
  else both (if i = endQuery a then .lit true else on)
    (plus (.lit true) (.pin ((i,2),.inr true)))

def prepare (a : Plan) (b : Bool) (i : Room a) :
    Fin (a.d+1) → Compact.Form (Point a) :=
  Fin.snoc (α := fun _ => Compact.Form (Point a))
    (fun j => both (keep a b i) (.pin ((i,if b then 1 else 0),.inl j)))
    (plus (.lit true) (keep a b i))

def raw (a : Plan) (o : ℕ) : Compact.Sheet (extra a) (Fields a) :=
  (arithmetic a o).step (place a) (fun t => prepare a t.1 t.2.1 t.2.2)

theorem charge (a : Plan) (o : ℕ) : (raw a o).size ≤
    (arithmetic a o).size + field_count a * 3 := by
  have e (b : Bool) (i : Room a) : (keep a b i).gates = 2 := by
    cases b
    · by_cases h : i = endQuery a <;> simp [keep,h,both,plus,gates]
    · rfl
  refine (arithmetic a o).step_cost (place a) _ _ ?_
  rintro ⟨b,i,j⟩
  cases j using Fin.lastCases <;> simp [prepare,both,plus,gates,e]

variable {R S : YoungDiagram} {a : Plan} {T : Table a}
    (h : Covers R S T) {o : ℕ} (fit : Fits R S a.d o) (v : Bool)

include h fit in
theorem keep_at (b : Bool) (i : Room a) :
    (keep a b i).eval ((arithmetic a o).read (profile a v T)) = live R S T b i := by
  have eq : (arithmetic a o).read (profile a v T) ((i,1),.inr false) =
      decide ((tile T i).s < (tile T i).r) := (tested h fit v i 1).1
  have u := (test_output h fit v i).2.2
  have p := (test_free h fit v i).2.2
  dsimp only at u p
  cases b
  · by_cases l : i = endQuery a
    · subst i; simp [keep,live,p]
    · simp [keep,live,u,p,l]
  · simp [keep,live,u,eq]

include h fit in
theorem value_on (b : Bool) (i : Room a) (on : live R S T b i = true) :
    (fun j : Fin a.d => (arithmetic a o).read (profile a v T)
      ((i,if b then 1 else 0),.inl j)) = Digit.binary a.d (number S T o b i) := by
  apply Digit.value_injective
  cases b with
  | false =>
    have sm : number S T o false i < 2^a.d := by
      have := fit.2
      have := row_bound S (tile T i).hi
      simp only [number,Bool.false_eq_true,↓reduceIte]
      omega
    rw [Digit.binary_value _ _ sm]
    exact (test_output h fit v i).1
  | true =>
    have le : (tile T i).r ≤ (tile T i).s := by
      simp only [live,↓reduceIte,Bool.and_eq_true,Bool.not_eq_true',
        decide_eq_false_iff_not,not_lt] at on
      exact on.2
    have sm : number S T o true i < 2^a.d := by
      have := fit.2
      have := (bounded h i).2.2.2
      simp only [number,↓reduceIte]
      omega
    rw [Digit.binary_value _ _ sm]
    exact (test_input h fit v i le).1

include h fit in
theorem row_bits (b : Bool) (i : Room a) (j : Fin (a.d+1)) :
    (raw a o).read (profile a v T) (b,i,j) = array R S T o b i j := by
  rw [raw,Compact.Sheet.step_read]
  by_cases on : live R S T b i = true
  · have e := value_on h fit v b i on
    cases j using Fin.lastCases with
    | last => simp [prepare,keep_at h fit v,on,array,Band.entry,Rect.code]
    | cast j =>
      simp only [prepare,Fin.snoc_castSucc,eval_both,eval_pin,keep_at h fit v,on,Bool.true_and,
        array,Band.entry,↓reduceIte,Rect.code]
      exact congrFun e j
  · cases j using Fin.lastCases <;>
      simp [prepare,keep_at h fit v,on,array,Band.entry,Band.vacant,Rect.code,Compact.binary_zero]

end Ends
end Cuts
end Fourier.Staircase.Cauchy
