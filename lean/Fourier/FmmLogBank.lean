import Fourier.BooleanBanks
import Fourier.FmmBoxWires
import Fourier.FmmUnsorted

/-!
# All rounded box logs, sharing a single divider workspace

The input is the open moment tape. Coordinates and moment fields are
accessed at public wire addresses. A separate oracle is evaluated once
per band and target. Only one such job's history is live at any time.
-/

namespace Fourier.Fmm.Integer.LogBank
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open Shared Expression

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k : ℕ} {S : Strict a X Y} {p : Positions S h}

def cells (a : Plan) (h : ℕ) := (a.d*4)*2^h
def index (a : Plan) (h : ℕ) : Band a.d × Fin (2^h) ≃ Fin (cells a h) :=
  (Equiv.prodCongr (order a.d) (Equiv.refl _)).trans finProdFinEquiv

def width (a : Plan) := magnitude a + 1

def cost (a : Plan) := 4500*(a.p+1)*width a ^ 2

variable (I : Input a n k) (H : ℕ)

def opened := (I.full H).ports.tape
def wires (b : Band a.d) (i : Fin (2^H)) : Wires a (n+I.scratch H) 0 :=
  let t := I.full H
  ⟨.nil,lift (n := n) t.ge I.z,lift (n := n) t.ge I.one,lift (n := n) t.ge ∘ I.coord i,
    fun r j => t.ports.output (order a.d b,r,i,j)⟩

theorem from_moments {I : Input a n k} {x : Bits n} (E : Input.Encodes p I x)
    (b : Band a.d) (i : Fin (2^h)) :
    (wires I h b i).Correct S b (p.point i) ((opened I h).values x) := by
  have e := (I.full h).ge
  have keep := I.full_keeps h
  exact ⟨(keep.use e x _).trans E.zero,(keep.use e x _).trans E.one,
    (keep.read e x _).trans (E.coord _ i.isLt),fun r => Input.full_correct E b r i⟩

def asJob {n k w : ℕ} (q : Bundle n k w) : Job n w := ⟨k,q.program,q.digits⟩

theorem asJob_action {n k w : ℕ} (q : Bundle n k w) (x : Bits n) :
    (asJob q).program.addAnswer (asJob q).output x (fun _ => false) =
    q.program.values x ∘ q.digits := by
  funext j
  simp [asJob,Program.addAnswer,Program.answer]

def job (j : Fin (cells a H)) : Job (n+I.scratch H) (width a) :=
  let t := (index a H).symm j
  let q := (wires I H t.1 t.2).result t.1
  asJob q

theorem fit (j : Fin (cells a H)) : (job I H j).size ≤ cost a := by
  let t := (index a H).symm j
  exact (division_size t.1 (width a) 0).trans_eq (Nat.zero_add _)

def circuit : Circuit (n+I.scratch H+cost a+cells a H*width a) :=
  Bank.circuit (job I H) (fit I H)

theorem price : (circuit I H).length ≤ cells a H * (30*cost a+width a) :=
  Bank.gates _ _

def entries (x : Bits n) : Fin (cells a H) → Bits (width a) :=
  Bank.answer (job I H) ((opened I H).values x) (fun _ _ => false)

theorem action (x : Bits n) :
    eval (circuit I H) (EuclideanSpace.basisFun _ ℂ (Bank.state (cost a)
      ((opened I H).values x) (fun _ _ => false))) =
      EuclideanSpace.basisFun _ ℂ (Bank.state (cost a) ((opened I H).values x)
        (entries I H x)) :=
  Bank.clean _ _ _ _

theorem exact {I : Input a n k} {x : Bits n} (E : Input.Encodes p I x)
    (b : Band a.d) (i : Fin (2^h)) :
    Signed.val (w := magnitude a) (entries I h x (index a h (b,i))) =
      logWord S.x S.y a b (p.point i) := by
  have he : entries I h x (index a h (b,i)) =
      ((wires I h b i).result b).program.values ((opened I h).values x) ∘
        ((wires I h b i).result b).digits := by
    let g := fun j : Band a.d × Fin (2^h) => asJob ((wires I h j.1 j.2).result j.1)
    let v := (opened I h).values x
    let out := fun j : Job (n+I.scratch h) (width a) =>
      j.program.addAnswer j.output v (fun _ => false)
    exact (congrArg (out ∘ g) ((index a h).symm_apply_apply (b,i))).trans
      (asJob_action ((wires I h b i).result b) v)
  rw [he]
  exact Wires.correct (from_moments E b i)

end Fourier.Fmm.Integer.LogBank
