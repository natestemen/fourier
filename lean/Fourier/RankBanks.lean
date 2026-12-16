import Fourier.LookupCircuit
import Fourier.RankTape
import Fourier.SignedInvolution

/-!
# Two physical banks of keys and symbols

The last record in each bank is a sentinel, and the last bit of
the input is a zero for the comparison circuit. The active count
is encoded by padding. All branch sizes use the identical gate list.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Transfer
open Comparator Frame Exterior.Rank
variable (h w : ℕ)

def bank := (2^h+1)*w
def width := bank h w + bank h w + 1

def cell (i : ℕ) : Fin (2^h+1) := ⟨min i (2^h), Nat.lt_succ_of_le (min_le_right _ _)⟩

def bits (v : ℕ → Bits w) : Bits (bank h w) :=
  fun i => let j := finProdFinEquiv.symm i
           v j.1.val j.2

def pack (x y : ℕ → Bits w) : Bits (width h w) :=
  Fin.snoc (α := fun _ => Bool) (Fin.append (bits h w x) (bits h w y)) false

def left : Frame (width h w) 0 w :=
  ⟨.nil,fun i j => ((finProdFinEquiv (cell h i,j)).castAdd (bank h w)).castSucc⟩

def right (i : ℕ) : Word w (width h w + 0) :=
  fun j => ((finProdFinEquiv (cell h i,j)).natAdd (bank h w)).castSucc

def last : Fin (width h w + 0) := Fin.last _

def scratch := count w (sort h id) 0

def compiled : Pair (width h w) (scratch h w) w :=
  plan (sort h id) (left h w) (right h w) (last h w)

def extract (T : Pair (width h w) (scratch h w) w) :
    Word (width h w) (width h w+scratch h w) :=
  Fin.snoc (α := fun _ => _) (Fin.append (T.back.outputs (2^h+1))
    (T.left.outputs (2^h+1))) (lift (count_ge _ _ _) (last h w))

variable {h w} {k : ℕ} (v : Exterior.Rank.Array (Frame.key (id : Fin w → Fin w)) k)
    (σ : Equiv.Perm (Fin k))

theorem cell_rows (hk : k ≤ 2^h) (i : ℕ) :
    v.rows σ (cell h i).val = v.rows σ i := by
  by_cases hi : i ≤ 2^h
  · simp [cell,hi]
  · have a : ¬ i < k := by omega
    have b : ¬ 2^h < k := by omega
    simp [Exterior.Rank.Array.rows,cell,min_eq_right (le_of_not_ge hi),a,b]

theorem left_at (hk : k ≤ 2^h) (y : ℕ → Bits w) :
    (left h w).bits (pack h w (v.rows σ) y) = v.rows σ := by
  funext i j
  change pack h w _ y (((finProdFinEquiv (cell h i,j)).castAdd (bank h w)).castSucc) = _
  simp only [pack,bank,Fin.snoc_castSucc,Fin.append_left,bits,Equiv.symm_apply_apply,cell_rows v σ hk]

theorem right_at (hk : k ≤ 2^h) (x : ℕ → Bits w) :
    (fun i => pack h w x (v.rows σ) ∘ right h w i) = v.rows σ := by
  funext i j
  simp only [Function.comp_apply,right,pack,bank,Fin.snoc_castSucc,Fin.append_right,bits,
    Equiv.symm_apply_apply,cell_rows v σ hk]

theorem last_at (h w : ℕ) (x y : ℕ → Bits w) :
    pack h w x y (last h w) = false := by
  simp [last,pack]

theorem extracted (h w : ℕ) (x y : ℕ → Bits w) :
    let T := compiled h w
    let z := pack h w x y
    T.left.tape.answer (extract h w T) z = pack h w (T.back.bits z) (T.left.bits z) := by
  intro T z
  funext i
  unfold width at i
  cases i using Fin.lastCases with
  | last =>
    have e : T.left.tape.values z (lift (count_ge w (sort h id) 0) (Transfer.last h w)) = false :=
      ((keeps (sort h id) (left h w) (right h w) (Transfer.last h w)).use _ z _).trans (last_at h w x y)
    simp only [Program.answer,extract,pack,Fin.snoc_last]
    exact e
  | cast j =>
    cases j using Fin.addCases with
    | left i =>
      simp only [Program.answer,extract,pack,Fin.snoc_castSucc,Fin.append_left]
      rfl
    | right i =>
      simp only [Program.answer,extract,pack,Fin.snoc_castSucc,Fin.append_right]
      rfl

end Fourier.CliffordT.Boolean.Arithmetic.Transfer
