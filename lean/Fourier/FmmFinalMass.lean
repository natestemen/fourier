import Fourier.FmmLogBank

/-!
# One correctly signed total log and its rounded exponential

A point's charge is minus the sign applied to its potential.
The summation uses a modular expression, then the small-argument
theorem justifies the final polynomial and signed rounding.
-/

namespace Fourier.Fmm.Integer.Final
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.RingTape Shared Expression

variable {a : Plan} {n k w : ℕ} {X Y : Type*} [Fintype X] [Fintype Y]
  [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)

def sum {α : Type} : List α → Term (Option α)
  | [] => .lit 0
  | i :: l => .add (.var (some i)) (sum l)

theorem sum_eval {α : Type} (s : Option α → ℤ) (l : List α) :
    (sum l).eval s = (l.map (fun i => s (some i))).sum := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [sum,Term.eval_add,Term.eval,ih,List.map_cons,List.sum_cons]

theorem sum_ops {α : Type} (l : List α) : (sum l).ops = l.length := by
  induction l with
  | nil => rfl
  | cons i l ih => rw [sum,Term.add,Term.ops,Term.ops,ih,List.length_cons,zero_add]

def total (a : Plan) : Term (Option (Band a.d)) :=
  .mul (.sub (.lit 0) (.var none)) (sum (List.ofFn (order a.d).symm))

theorem total_ops (a : Plan) : (total a).ops = a.d*4+2 := by
  simp only [total,Term.mul,Term.sub,Term.ops,sum_ops,List.length_ofFn]
  omega

def values (z : ℕ) (charge : ℤ) : Option (Band a.d) → ℤ
  | none => charge
  | some b => logWord S.x S.y a b z

theorem total_eval (z : ℕ) (charge : ℤ) :
    (total a).eval (values S z charge) = totalLog S.x S.y a z (-charge) := by
  rw [total,Term.eval_mul,Term.eval_sub,Term.eval,Term.eval,sum_eval,List.map_ofFn,
    List.sum_ofFn,totalLog,zero_sub]
  exact congrArg (fun u => -charge*u) ((order a.d).symm.sum_comp
    (fun b => logWord S.x S.y a b z))

def expEnv (C : Env (Option (Band a.d)) n k w) : Env Unit n ((total a).last w k) w :=
  let q := (total a).compile C
  let g := (total a).ge w k
  ⟨q.program,lift g C.z,lift g C.one,fun _ => q.digits⟩

def endAt (a : Plan) (w k : ℕ) := (finish a).last w ((total a).last w k)
def compute (C : Env (Option (Band a.d)) n k (w+1)) :
    Bundle n (endAt a (w+1) k) (w+1) :=
  (finish a).compile (expEnv (a := a) C)

theorem ge (a : Plan) (w k : ℕ) : k ≤ endAt a w k :=
  ((total a).ge _ _).trans ((finish a).ge _ _)

theorem price (a : Plan) (w k : ℕ) : endAt a w k ≤
    k + (11*(a.d*4+2)+1500*(a.p+1))*w^2 := by
  have t := (total a).charge w k
  rw [total_ops] at t
  apply (finish_size a w _).trans
  linarith only [t]

theorem keeps (C : Env (Option (Band a.d)) n k (w+1)) :
    Keeps C.tape (compute (a := a) C).program :=
  ((total a).preserves C).trans ((finish a).preserves (expEnv (a := a) C)) ((total a).ge _ _)

theorem correct {C : Env (Option (Band a.d)) n k (w+1)}
    {x : Bits n} {z : ℕ} {charge : ℤ}
    (E : C.Holds x (values S z charge))
    (h : Fits (base a) (totalLog S.x S.y a z (-charge)))
    (hw : 6*a.W < w) :
    let q := compute (a := a) C
    Signed.get q.program q.digits x =
      round a.B (exponential a.p (totalLog S.x S.y a z (-charge))) := by
  have he : (expEnv (a := a) C).Holds x (fun _ => totalLog S.x S.y a z (-charge)) := by
    have e := (total a).preserves C
    have le := (total a).ge (w+1) k
    refine ⟨(e.use le _ _).trans E.zero,(e.use le _ _).trans E.one,fun _ => ?_⟩
    have t := (total a).modular E
    rw [total_eval] at t
    exact t
  exact finish_exact he h hw

end Fourier.Fmm.Integer.Final
