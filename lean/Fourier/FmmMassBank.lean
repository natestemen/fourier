import Fourier.FmmMassWires

/-!
# The physical mass bank

Each target receives one signed summation and one rounded exponential.
A live row or ordinary column has the exact integer specified by the
residue evaluator. Inactive nodes write zero. The distinguished star
does not require an exponential and has the public mass 2^B.
-/

namespace Fourier.Fmm.Integer.Final
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.RingTape Shared Expression

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k N : ℕ} {S : Strict a X Y} {p : Positions S h}

theorem table_width (a : Plan) : a.R ≤ magnitude a+1 := by
  have h := base_le a
  unfold base Plan.p at h
  rw [mag_eq,Plan.R]
  omega

def cost (a : Plan) :=
  (11*(a.d*4+2)+1500*(a.p+1))*(magnitude a+1)^2 + 3*a.R + a.R

def clipped (C : Env (Option (Band a.d)) N 0 (magnitude a+1)) (act : Fin N) :
    Bundle N (endAt a (magnitude a+1) 0 + 3*a.R + a.R) a.R :=
  let q := compute (a := a) C
  let e := ge a (magnitude a+1) 0
  Signed.clip q.program (lift e C.z) (lift e act) q.digits (table_width a)

theorem clip_result (C : Env (Option (Band a.d)) N 0 (magnitude a+1)) (act : Fin N)
    (y : Bits N) (hz : C.tape.values y C.z = false) :
    let q := compute (a := a) C
    (clipped (a := a) C act).number y =
      ((Signed.get q.program q.digits y).toNat % 2^a.R)*(C.tape.values y act).toNat := by
  let q := compute (a := a) C
  let e := ge a (magnitude a+1) 0
  have keep : Keeps C.tape q.program := keeps (a := a) _
  refine (Signed.clip_value q.program (lift e C.z) (lift e act) q.digits (table_width a)
    y ((keep.use e y C.z).trans hz)).trans ?_
  rw [keep.use]

variable (I : Input a n k) (H : ℕ)

def job (i : Fin (2^H)) : Job (inputSize I H) a.R :=
  LogBank.asJob (clipped (a := a) (env I H i) (priorCharge I H i 0))

theorem fit (i : Fin (2^H)) : (job I H i).size ≤ cost a := by
  change endAt a (magnitude a+1) 0 + 3*a.R + a.R ≤ _
  have e := price a (magnitude a+1) 0
  unfold cost
  omega

def circuit : Circuit (inputSize I H + cost a + 2^H*a.R) :=
  Bank.circuit (job I H) (fit I H)

def entries (x : Bits n) : Fin (2^H) → Bits a.R :=
  Bank.answer (job I H) (input I H x) (fun _ _ => false)

theorem gates : (circuit I H).length ≤ 2^H * (30*cost a+a.R) := Bank.gates _ _

theorem action (x : Bits n) :
    eval (circuit I H) (EuclideanSpace.basisFun _ ℂ (Bank.state (cost a)
      (input I H x) (fun _ _ => false))) =
      EuclideanSpace.basisFun _ ℂ (Bank.state (cost a) (input I H x) (entries I H x)) :=
  Bank.clean _ _ _ _

variable {I} {x : Bits n} (E : I.Encodes p x)
include E

theorem read_entry (i : Fin (2^h)) :
    let q := compute (a := a) (env I h i)
    Compare.value (entries I h x i) =
      ((Signed.get q.program q.digits (input I h x)).toNat % 2^a.R) *
        (if p.charge i = 0 then 0 else 1) := by
  let c := clipped (a := a) (env I h i) (priorCharge I h i 0)
  have e : entries I h x i = c.program.values (input I h x) ∘ c.digits :=
    LogBank.asJob_action c _
  rw [e]
  refine (clip_result (a := a) (env I h i) (priorCharge I h i 0) (input I h x) (held E i).zero).trans ?_
  exact congrArg (_ * ·) (active E i)

theorem padding (i : Fin (2^h)) (off : i ∉ Set.range p.pos) : Compare.value (entries I h x i) = 0 := by
  have e := read_entry E i
  dsimp only at e
  rw [p.pad i off,if_pos rfl,mul_zero] at e
  exact e

theorem live (i : Fin (2^h)) (on : p.charge i ≠ 0)
    (small : Fits (base a) (totalLog S.x S.y a (p.point i) (-p.charge i))) :
    Compare.value (entries I h x i) = word S.x S.y a (p.point i) (-p.charge i) % 2^a.R := by
  have t : 6*a.W < magnitude a := by rw [mag_eq]; omega
  have e := correct S (held E i) small t
  have eq := read_entry E i
  dsimp only at eq e
  rw [e,if_neg on,mul_one] at eq
  exact eq

theorem row (i : X) :
    Compare.value (entries I h x (p.pos (.inl i))) = S.rowWord i := by
  have c : p.charge (p.pos (.inl i)) = -1 := p.sign _
  have hc : p.charge (p.pos (.inl i)) ≠ 0 := by rw [c]; decide
  have u : Fits (base a) (totalLog S.x S.y a (p.point (p.pos (.inl i)))
      (-p.charge (p.pos (.inl i)))) := by
    rw [p.active,c,neg_neg]
    exact total_row S i
  rw [live E _ hc u,p.active,c,neg_neg]
  change Integer.row S.x S.y a i % 2^a.R = _
  rw [row_eq,Nat.mod_eq_of_lt]
  exact (mass_cap (S.rowWord_spec i) (S.row_range i).2).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold Plan.R; omega))

theorem col (j : Y) :
    Compare.value (entries I h x (p.pos (.inr j))) = S.colWord (some j) := by
  have c : p.charge (p.pos (.inr j)) = 1 := p.sign _
  have hc : p.charge (p.pos (.inr j)) ≠ 0 := by rw [c]; decide
  have u : Fits (base a) (totalLog S.x S.y a (p.point (p.pos (.inr j)))
      (-p.charge (p.pos (.inr j)))) := by
    rw [p.active,c]
    exact total_col S j
  rw [live E _ hc u,p.active,c]
  change Integer.col S.x S.y a (some j) % 2^a.R = _
  rw [col_eq,Nat.mod_eq_of_lt]
  exact (mass_cap (S.colWord_spec (some j)) (S.col_range (some j)).2).trans_le
    (Nat.pow_le_pow_right (by decide) (by unfold Plan.R; omega))

end Fourier.Fmm.Integer.Final
