import Fourier.RankCircuit
import Fourier.PermutationLabels
import Fourier.SeedHadamard

/-!
# Physical labels of the antisymmetrizer

Use one extra sentinel record at the end of each bank. The record
stays outside the active sorting network. The input and output
codes are injective even on tuples with repeated symbols.
-/

noncomputable section
open scoped Classical
namespace Fourier.CliffordT.Antisym
open Boolean Arithmetic Transfer Exterior Exterior.Seed
variable {h w k : ℕ} {α : Type} [LinearOrder α]

abbrev Codeword (w : ℕ) := Fin (2^w)
abbrev Labels (h w : ℕ) := Fin (2^h) → Codeword w

def padded (x : Fin k → Codeword w) (i : ℕ) :=
  Digit.binary w (if hi : i < k then (x ⟨i,hi⟩).val else 2^w-1)

theorem padded_inj {x y : Labels h w} (eq : ∀ i < 2^h, padded x i = padded y i) :
    x = y := by
  funext i
  have e : Digit.binary w (x i).val = Digit.binary w (y i).val := by
    simpa only [padded,dif_pos i.isLt] using eq i.val i.isLt
  exact Fin.ext ((Digit.binary_value _ _ (x i).isLt).symm.trans
    ((congrArg Compare.value e).trans (Digit.binary_value _ _ (y i).isLt)))

def sorted (e : α ↪o Codeword w) (P : Basis α k) : Transfer.Sorted w k where
  live i := Digit.binary w (e (Exterior.word P i)).val
  pad := Digit.binary w (2^w-1)
  ordered := by
    intro i j hij
    simp only [Function.comp_apply,Frame.key,Function.comp_id,
      Digit.binary_value _ _ (e _).isLt,Int.ofNat_lt]
    exact e.strictMono ((P.val.orderEmbOfFin P.property).strictMono hij)
  above := by
    intro i
    have t : 2^w-1 < 2^w := Nat.sub_lt (by positivity) (by decide)
    simp only [Frame.key,Function.comp_id,Digit.binary_value _ _ (e _).isLt,
      Digit.binary_value _ _ t,Int.ofNat_le]
    exact Nat.le_sub_one_of_lt (e _).isLt

theorem sorted_rows (e : α ↪o Codeword w) (P : Basis α k) (σ : Equiv.Perm (Fin k)) :
    (sorted e P).rows σ = padded (e ∘ reorder P σ) := by
  funext i
  unfold Exterior.Rank.Array.rows padded
  split <;> rfl

def packed (x y : Labels h w) := pack h w (padded x) (padded y)

theorem packed_inj {x y u v : Labels h w} (eq : packed x y = packed u v) :
    x = u ∧ y = v := by
  have both : Fin.append (Transfer.bits h w (padded x)) (Transfer.bits h w (padded y)) =
      Fin.append (Transfer.bits h w (padded u)) (Transfer.bits h w (padded v)) := by
    funext i
    simpa only [packed,pack,Fin.snoc_castSucc] using congrFun eq i.castSucc
  constructor
  · apply padded_inj
    intro i hi
    funext j
    have e := congrFun both ((finProdFinEquiv ((⟨i,by omega⟩ : Fin (2^h+1)),j)).castAdd (bank h w))
    simpa only [bank,Fin.append_left,Transfer.bits,Equiv.symm_apply_apply] using e
  · apply padded_inj
    intro i hi
    funext j
    have e := congrFun both ((finProdFinEquiv ((⟨i,by omega⟩ : Fin (2^h+1)),j)).natAdd (bank h w))
    simpa only [bank,Fin.append_right,Transfer.bits,Equiv.symm_apply_apply] using e

def first (x y : Labels h w) : Bits (wires h w) :=
  layout (scratch h w) (packed x y) (Involution.zero _)

def second (x y : Labels h w) : Bits (wires h w) :=
  layout (scratch h w) (Involution.zero _) (packed x y)

theorem first_inj {x y u v : Labels h w} (eq : first x y = first u v) : x = u ∧ y = v := by
  apply packed_inj
  funext i
  exact (layout_input _ _ i).symm.trans ((congrFun eq _).trans (layout_input _ _ i))

theorem second_inj {x y u v : Labels h w} (eq : second x y = second u v) : x = u ∧ y = v := by
  apply packed_inj
  funext i
  exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))

theorem words_inj {P Q : Basis α k} (eq : Exterior.word P = Exterior.word Q) : P = Q :=
  ((reorder_eq_iff P Q 1 1).mp eq).1

variable (e : α ↪o Codeword w)

theorem coded_inj {x y : Fin k → α} (eq : e ∘ x = e ∘ y) : x = y :=
  funext fun i => e.injective (congrFun eq i)

end Fourier.CliffordT.Antisym
