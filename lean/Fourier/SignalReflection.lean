import Fourier.SignalSource
import Fourier.BooleanOracle

/-!
# Compiled signed reflection about an arbitrary raw source

A straight-line zero test computes a flag and its complement. Choosing
which output receives Z implements either reflection sign exactly.
The same scratch is returned after every call, including on dirty signals.
-/

namespace Fourier.CliffordT.Source
open Boolean Reversible Amplification
variable {s n k N : ℕ}

/-- Phase a Boolean output and reverse the whole computation. -/
def phaseWord (p : Program n k) (fit : n+k ≤ N) (o : Fin (n+k)) : Circuit N :=
  let gs := lower (p.compute fit)
  gs ++ [.phase (o.castLE fit) .z] ++ reverse gs

theorem phaseWord_price (p : Program n k) (fit : n+k ≤ N) (o : Fin (n+k)) :
    (phaseWord p fit o).length = 2*p.cost+1 := by
  simp only [phaseWord,List.length_append,List.length_cons,List.length_nil,reverse_length,
    ←bill_eq_length,p.compute_bill]
  omega

noncomputable section

theorem phase_basis (x : Bits N) (o : Fin N) :
    (Gate.phase o .z).unitary (EuclideanSpace.basisFun _ ℂ x) =
      if x o then -EuclideanSpace.basisFun _ ℂ x else EuclideanSpace.basisFun _ ℂ x := by
  ext b
  rw [Gate.column]
  cases e : x o <;> by_cases d : b = x <;>
    simp [e,d,Gate.diag,Gate.off,Phase.value,EuclideanSpace.basisFun_apply]

theorem phaseWord_basis (p : Program n k) (fit : n+k ≤ N) (o : Fin (n+k))
    (x : Bits n) (h : n ≤ N := by omega) :
    eval (phaseWord p fit o) (embed h (EuclideanSpace.basisFun _ ℂ x)) =
      if p.values x o then -embed h (EuclideanSpace.basisFun _ ℂ x)
        else embed h (EuclideanSpace.basisFun _ ℂ x) := by
  have e := (p.compute_correct fit x (pad h x) (pad_wire h x)
    (fun i lo _ => pad_outside h x i lo)).1 o
  rw [phaseWord,embed_basis,eval_append,eval_append,eval_cons,eval_nil,
    eval_lower_basis,phase_basis,e,←eval_lower_basis,eval_reverse]
  split <;> simp

end

def input (k : ℕ) (i : Fin n) : Fin (n+k) := i.castLE (Nat.le_add_right n k)

theorem input_eq (p : Program n k) (x : Bits n) (i : Fin n) :
    p.values x (input k i) = x i := by
  induction p with
  | nil => rfl
  | @snoc k p op ih =>
    change (p.snoc op).values x (input k i).castSucc = _
    rw [Program.values_old,ih]

def depth (l : List (Fin n)) : ℕ := 2*l.length+1

def zeroProgram (u : Fin n) : (l : List (Fin n)) → Program n (depth l+1)
  | [] => (Program.nil.snoc (.xor u u)).snoc (.neg (Fin.last n))
  | i::l =>
    let a := zeroProgram u l
    let b := a.snoc (.neg (input (depth l+1) i))
    b.snoc (.and (Fin.last _).castSucc (Fin.last _))

def flag (l : List (Fin n)) : Fin (n+(depth l+1)) := Fin.last (n+depth l)

theorem zeroProgram_spec (u : Fin n) (l : List (Fin n)) (x : Bits n) :
    (zeroProgram u l).values x (flag l) = true ↔ ∀ i ∈ l, x i = false := by
  induction l with
  | nil =>
    simp [zeroProgram,flag,depth,Op.read,Program.values,Fin.snoc_last]
  | cons i l ih =>
    let a := zeroProgram u l
    let op : Op (n+(depth l+1)) := .neg (input (depth l+1) i)
    change ((a.snoc op).snoc (.and (flag l).castSucc (Fin.last (n+(depth l+1))))).values x (Fin.last (n+(depth l+2))) = true ↔ _
    rw [Program.values_new,Op.read,Program.values_old,Program.values_new]
    simp only [op,Op.read,input_eq,Bool.and_eq_true,Bool.not_eq_true',List.forall_mem_cons]
    exact (and_congr ih Iff.rfl).trans and_comm

def test (u : Fin n) (l : List (Fin n)) : Program n (depth l+2) :=
  (zeroProgram u l).snoc (.neg (flag l))

/-- A true bit requests the negative reflection. -/
def result (l : List (Fin n)) (negative : Bool) : Fin (n+(depth l+2)) :=
  if negative then (flag l).castSucc else Fin.last _

def tailWires (s n : ℕ) : List (Fin n) := (List.finRange n).filter fun i => decide (s ≤ i.val)

theorem tail_size (s n : ℕ) : (tailWires s n).length ≤ n :=
  (List.length_filter_le _ _).trans_eq List.length_finRange

theorem test_spec (u : Fin n) (s : ℕ) (x : Bits n) (negative : Bool) :
    (test u (tailWires s n)).values x (result (tailWires s n) negative) =
      if clean (s := s) x then negative else !negative := by
  have h : (zeroProgram u (tailWires s n)).values x (flag (tailWires s n)) = true ↔
      clean (s := s) x := by
    simp [zeroProgram_spec,tailWires,clean]
  cases negative <;> cases e : (zeroProgram u (tailWires s n)).values x (flag (tailWires s n)) <;>
    simp [result,test,Op.read,e,←h]

def scratch (n : ℕ) := 2*n+3

theorem fits (s n : ℕ) : n+(depth (tailWires s n)+2) ≤ n+scratch n := by
  unfold depth scratch
  have := tail_size s n
  omega

def reflect (u : Fin n) (s : ℕ) (negative : Bool) : Circuit (n+scratch n) :=
  phaseWord (test u (tailWires s n)) (fits s n) (result (tailWires s n) negative)

theorem reflect_price (u : Fin n) (s : ℕ) (negative : Bool) :
    (reflect u s negative).length ≤ 60*n+91 := by
  rw [reflect,phaseWord_price]
  apply le_trans (Nat.add_le_add_right (Nat.mul_le_mul_left 2 (test u (tailWires s n)).cost_le) 1)
  unfold depth
  have := tail_size s n
  omega

noncomputable section

def extend (n : ℕ) : State n →ₗᵢ[ℂ] State (n+scratch n) := embed (Nat.le_add_right _ _)

theorem reflect_correct (u : Fin n) (h : s ≤ n) (negative : Bool) (ψ : State n) :
    eval (reflect u s negative) (extend n ψ) =
      if negative then -extend n (Amplification.refl (embed h) ψ)
      else extend n (Amplification.refl (embed h) ψ) := by
  have e (x : Bits n) : eval (reflect u s negative) (extend n (EuclideanSpace.basisFun _ ℂ x)) =
      (if negative then (-1:ℂ) else 1) •
        extend n (Amplification.refl (embed h) (EuclideanSpace.basisFun _ ℂ x)) := by
    rw [reflect,extend,phaseWord_basis,test_spec,reflect_basis]
    cases negative <;> by_cases hx : clean (s := s) x <;> simp [hx]
  rw [←(EuclideanSpace.basisFun (Bits n) ℂ).sum_repr ψ]
  simp only [map_sum,map_smul,e]
  cases negative <;> simp

end
end Fourier.CliffordT.Source
