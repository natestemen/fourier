import Fourier.FmmMomentProgram

/-!
# Clean Clifford+T oracle for the full array of signed moments

The answer layout is (band, order, point, digit) in product order.
Every output block has its exact signed value at all valid points.
The circuit acts by XOR on arbitrary answer words and restores the
complete shared work area. The following bounds include switch bits,
adder carries, all retained arithmetic, and the inverse pass.
-/

namespace Fourier.Fmm.Shared.Input
open FiniteExterior CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable {a : Plan} {X Y : Type*} [Fintype X] [Fintype Y] [DecidableEq X] [DecidableEq Y]
  {h n k : ℕ} {S : Strict a X Y} {p : Positions S h}

def widthOut (a : Plan) (h : ℕ) := (a.d*4)*((a.p+1)*2^h)
def count (a : Plan) (h : ℕ) := widthOut a h * span a

def index (a : Plan) (h : ℕ) : Band a.d × Fin (a.p+1) × Fin (2^h) ≃ Fin (widthOut a h) :=
  (Equiv.prodCongr (order a.d) finProdFinEquiv).trans finProdFinEquiv

variable (I : Input a n k) (H : ℕ)

def scratch := (I.full H).last

def array : Arithmetic.Frame n (I.scratch H) (span a) :=
  let t := (I.full H).ports
  ⟨t.tape,fun i =>
    if hi : i < widthOut a H then
      let j := (index a H).symm ⟨i,hi⟩
      fun s => t.output (order a.d j.1,j.2.1,j.2.2,s)
    else fun _ => lift (I.full H).ge I.z⟩

def circuit : Circuit (n+I.scratch H+count a H) :=
  (I.array H).oracle (widthOut a H)

def answer (x : Bits n) : Bits (count a H) := (I.array H).answers (widthOut a H) x

theorem clean (x : Bits n) (y : Bits (count a H)) :
    eval (I.circuit H) (EuclideanSpace.basisFun _ ℂ (layout (I.scratch H) x y)) =
      EuclideanSpace.basisFun _ ℂ
        (layout (I.scratch H) x (fun j => y j ^^ I.answer H x j)) :=
  (I.array H).oracle_action _ x y

theorem gates : (I.circuit H).length ≤ 30*(k+a.d*4*budget a H) + count a H :=
  ((I.array H).oracle_gates _).trans
    (Nat.add_le_add_right (Nat.mul_le_mul_left _ (I.full_size H)) _)

theorem space : I.scratch H + count a H ≤ k + a.d*4*budget a H + count a H :=
  Nat.add_le_add_right (I.full_size H) _

variable {I} {x : Bits n} (E : Encodes p I x)
include E

theorem answer_exact (b : Band a.d) (r : Fin (a.p+1)) (i : Fin (2^h)) :
    signed a (Frame.block (m := widthOut a h) (b := span a)
      (I.answer h x) (index a h (b,r,i))) =
      Evaluator.moment S.x S.y a b (p.point i) r := by
  rw [answer,Frame.block_answers]
  have eq : (I.array h).bits x (index a h (b,r,i)) =
      fun j => (I.full h).ports.bits x (order a.d b,r,i,j) := by
    funext j
    simp only [Frame.bits,Function.comp_apply,array,dif_pos (Fin.isLt _),Fin.eta,
      Equiv.symm_apply_apply,Ports.bits]
    rfl
  rw [eq,full_correct E]

theorem answers_node (b : Band a.d) (r : Fin (a.p+1)) (i : X ⊕ Y) :
    signed a (Frame.block (m := widthOut a h) (b := span a)
      (I.answer h x) (index a h (b,r,p.pos i))) =
      Evaluator.moment S.x S.y a b (Evaluator.point S.x S.y i) r := by
  rw [answer_exact E,p.active]

end Fourier.Fmm.Shared.Input
