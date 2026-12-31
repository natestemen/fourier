import Fourier.StaircaseCauchyCutoff
import Fourier.StaircaseCauchyInclusive
import Fourier.StaircaseCauchyRung

/-!
# Physical word layout for retained row runs

Each record stores four little-endian integers, in the order lo,
hi, R[lo], S[lo]. The orientation bit and all records follow the
compact rank-ordered coordinates. No signed weights or sorted merge
addresses are required on input.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
open DiagramWindow

abbrev Table (a : Plan) := Fin (2*a.K) → Tile

def width (a : Plan) := 2*a.K*(4*a.d)
def extra (a : Plan) := 1 + width a
def bits (a : Plan) := Compact.bits a + extra a

def index (a : Plan) : (Bool × Fin a.K) ≃ Fin (2*a.K) :=
  (Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans finProdFinEquiv

def letter (t : Tile) : Fin 4 → ℕ := ![t.lo,t.hi,t.r,t.s]

def alphabet (a : Plan) : (Fin (2*a.K) × Fin 4 × Fin a.d) ≃ Fin (width a) :=
  (Equiv.prodCongr (Equiv.refl _) finProdFinEquiv).trans finProdFinEquiv

def words (a : Plan) (T : Table a) : Bits (width a) :=
  (fun i : Fin (2*a.K) × Fin 4 × Fin a.d =>
    Digit.binary a.d (letter (T i.1) i.2.1) i.2.2) ∘ (alphabet a).symm

def orientation (a : Plan) : Fin (bits a) :=
  Fin.natAdd (Compact.bits a) ((0 : Fin 1).castAdd (width a))

def geom (a : Plan) (i : Fin (Compact.bits a)) : Fin (bits a) := i.castAdd (extra a)

def addr (a : Plan) (j : Fin (2*a.K)) (b : Fin 4) (i : Fin a.d) : Fin (bits a) :=
  Fin.natAdd (Compact.bits a) (Fin.natAdd 1 (alphabet a (j,b,i)))

variable {R S : YoungDiagram} (c : Compatible R S) {a : Plan} (w : (window c).Placement a)
    (v : Bool) (T : Table a)

def input : Bits (bits a) :=
  Fin.append (Compact.signed c w) (Fin.append (fun _ : Fin 1 => v) (words a T))

theorem flag : input c w v T (orientation a) = v := by
  simp only [input,orientation,Fin.append_right,Fin.append_left]

theorem geo (i : Fin (Compact.bits a)) :
    input c w v T (geom a i) = Compact.signed c w i := Fin.append_left _ _ _

theorem read_letter (j : Fin (2*a.K)) (b : Fin 4) :
    input c w v T ∘ addr a j b = Digit.binary a.d (letter (T j) b) := by
  funext i
  simp [input,addr,words]

theorem first_bit (j : Fin (2*a.K)) (b : Fin 4) (hd : 0 < a.d) :
    input c w v T (addr a j b ⟨0,hd⟩) = decide (letter (T j) b % 2 = 1) := by
  have bit {d : ℕ} (h : 0 < d) (z : ℕ) :
      Digit.binary d z ⟨0,h⟩ = decide (z % 2 = 1) := by
    cases d with
    | zero => omega
    | succ d => exact Fin.cons_zero _ _
  exact (congrFun (read_letter c w v T j b) ⟨0,hd⟩).trans (bit _ _)

namespace Rows

def init (a : Plan) := Compact.Sheet.start (orientation a)

def field (a : Plan) (i : Fin (2*a.K)) (b : Fin 4) : Word a.d (bits a+(init a).size) :=
  (init a).env.source ∘ addr a i b

def ordinal (a : Plan) (j : ℕ) : Fin (2*a.K) :=
  if h : j < 2*a.K then ⟨j,h⟩ else ⟨0,by have := a.positive; omega⟩

def args (a : Plan) (o j : ℕ) : Rung.Args a.d (bits a+(init a).size) :=
  let i := ordinal a j
  ⟨(init a).env.const false,field a i 0,field a i 2,field a i 3,
    (init a).env.const ∘ Digit.binary a.d o⟩

theorem field_value (i : Fin (2*a.K)) (b : Fin 4) (fit : letter (T i) b < 2^a.d) :
    Arithmetic.read (init a).tape (field a i b) (input c w v T) = letter (T i) b := by
  change Compare.value ((init a).read (input c w v T) ∘ addr a i b) = _
  rw [init,Compact.Sheet.start_read,read_letter,Digit.binary_value _ _ fit]

theorem known {o : ℕ} (fit : Fits R S a.d o) (h : Covers R S T) (j : ℕ) :
    let t := T (ordinal a j)
    Rung.Known (init a).tape (args a o j) (input c w v T) t.lo t.r t.s o := by
  let i := ordinal a j
  obtain ⟨lo,hi,r,s⟩ := h.bounded i
  have := fit.1
  have := fit.2
  refine ⟨(init a).env.valid _ _,field_value c w v T i 0 ?_,field_value c w v T i 2 ?_,
    field_value c w v T i 3 ?_,?_⟩
  · change (T i).lo < _
    omega
  · change (T i).r < _
    omega
  · change (T i).s < _
    omega
  · have e : (init a).tape.values (input c w v T) ∘ (args a o j).origin = Digit.binary a.d o :=
      funext fun m => (init a).env.valid _ _
    rw [Arithmetic.read,e,Digit.binary_value _ _ (by omega)]

end Rows
end Cuts
end Fourier.Staircase.Cauchy
