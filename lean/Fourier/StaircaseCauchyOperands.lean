import Fourier.StaircaseCauchyNeighbor

/-!
# Wire selectors for the three endpoint tests

The fields are the current end k, the two lengths on the interval
ending at k, and the two lengths supplied by the lookup at k. No
successor pointer or row index above k has to be computed.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow
namespace Ends
open Rows (Room)

inductive Side where
  | cut
  | oldR
  | oldS
  | nextR
  | nextS

def Side.atRow {a : Plan} (R S : YoungDiagram) (T : Table a) (j : Room a) : Side → ℕ
  | .cut => (tile T j).hi
  | .oldR => (tile T j).r
  | .oldS => (tile T j).s
  | .nextR => R.rowLen (tile T j).hi
  | .nextS => S.rowLen (tile T j).hi

def tape (a : Plan) := (neighbor a).result.tape
def cells (a : Plan) := Gather.Bank.last (Shared.height a) a.d (a.d+a.d) (fresh a).size

def kept (a : Plan) : Keeps (fresh a).tape (tape a) := (neighbor a).keeps
def grow (a : Plan) : (fresh a).size ≤ cells a := Gather.Bank.ge _ _ _ _

def digit (a : Plan) (j : Room a) : Side → Word a.d (extra a + cells a)
  | .cut => lift (grow a) ∘ pin a j 1
  | .oldR => lift (grow a) ∘ pin a j 2
  | .oldS => lift (grow a) ∘ pin a j 3
  | .nextR => (neighbor a).result.reg (Gather.ask j) ∘ Fin.castAdd a.d
  | .nextS => (neighbor a).result.reg (Gather.ask j) ∘ Fin.natAdd a.d

def lit (a : Plan) := lift (n := extra a) (grow a) ∘ (fresh a).env.const

variable {R S : YoungDiagram} {a : Plan} {T : Table a}
    (h : Covers R S T) {o : ℕ} (fit : Fits R S a.d o) (v : Bool)

theorem lit_read (a : Plan) (x : Bits (extra a)) (b : Bool) :
    (tape a).values x (lit a b) = b := ((kept a).use (grow a) x _).trans
      ((fresh a).env.valid _ _)

include h fit in
theorem field_fit (j : Room a) (u : Side) : Side.atRow R S T j u < 2^a.d := by
  have := bounded h j
  have := fit.1
  have := fit.2
  have := row_bound R (tile T j).hi
  have := row_bound S (tile T j).hi
  cases u <;> simp only [Side.atRow] <;> omega

include h fit in
theorem read_side (j : Room a) (u : Side) :
    Arithmetic.read (tape a) (digit a j u) (profile a v T) = Side.atRow R S T j u := by
  let x := profile a v T
  have current (b : Fin 4) :
      (tape a).values x ∘ (lift (n := extra a) (grow a) ∘ pin a j b) =
        Digit.binary a.d (letter (tile T j) b) :=
    (show _ = (fresh a).tape.values x ∘ pin a j b from
      funext fun i => (kept a).use _ x _).trans (at_pin T v _ _)
  have eq : (tape a).values x ∘ digit a j u = Digit.binary a.d (Side.atRow R S T j u) := by
    cases u with
    | cut => exact current 1
    | oldR => exact current 2
    | oldS => exact current 3
    | nextR =>
      funext i
      change (neighbor a).result.bits (profile a v T) (Gather.ask j) (i.castAdd a.d) = _
      rw [after h v fit,pair,Fin.append_left]
      rfl
    | nextS =>
      funext i
      change (neighbor a).result.bits (profile a v T) (Gather.ask j) (Fin.natAdd a.d i) = _
      rw [after h v fit,pair,Fin.append_right]
      rfl
  rw [Arithmetic.read,eq,Digit.binary_value _ _ (field_fit h fit j u)]

def operands : Fin 3 → Side × Side :=
  ![(.oldR,.nextS),(.oldS,.oldR),(.nextR,.nextS)]

def left (u : Fin 3) := (operands u).1
def right (u : Fin 3) := (operands u).2

def args (a : Plan) (o : ℕ) (j : Room a) (u : Fin 3) : Rung.Args a.d (extra a+cells a) :=
  ⟨lit a false,digit a j .cut,digit a j (left u),digit a j (right u),
    lit a ∘ Digit.binary a.d o⟩

include h fit in
theorem args_known (j : Room a) (u : Fin 3) :
    Rung.Known (tape a) (args a o j u) (profile a v T) (tile T j).hi
      (Side.atRow R S T j (left u)) (Side.atRow R S T j (right u)) o := by
  refine ⟨lit_read _ _ _,read_side h fit v j .cut,read_side h fit v j (left u),
    read_side h fit v j (right u),?_⟩
  have e : (tape a).values (profile a v T) ∘ (args a o j u).origin = Digit.binary a.d o :=
    funext fun _ => lit_read _ _ _
  have := fit.2
  rw [Arithmetic.read,e,Digit.binary_value _ _ (by omega)]

end Ends
end Cuts
end Fourier.Staircase.Cauchy
