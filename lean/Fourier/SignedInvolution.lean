import Fourier.DigitWiring
import Fourier.SignalReflection
import Fourier.RankReplay

/-!
# Clean signed evaluation of an involution on a promise

The first oracle writes the image into a blank bank. Interchanging
the two banks in the addressing of the second oracle clears the source
exactly. Its output is in the second bank, with all work zero.
-/

namespace Fourier.CliffordT.Boolean
open Reversible Equiv Exterior.Rank

namespace Involution
variable {n k : ℕ}

def index (n k i : ℕ) := if i < n then n+k+i else if n+k ≤ i then i-(n+k) else i

def other (n k : ℕ) (i : Fin (n+k+n)) : Fin (n+k+n) :=
  ⟨index n k i.val,by unfold index; split_ifs <;> omega⟩

theorem twice (n k : ℕ) (i : Fin (n+k+n)) : other n k (other n k i) = i := by
  apply Fin.ext
  change index n k (index n k i.val) = i.val
  unfold index
  split_ifs <;> omega

def exchange (n k : ℕ) : Perm (Fin (n+k+n)) where
  toFun := other n k
  invFun := other n k
  left_inv := twice n k
  right_inv := twice n k

theorem swapped (x y : Bits n) (k : ℕ) :
    layout k x y ∘ exchange n k = layout k y x := by
  funext i
  change layout k x y (other n k i) = layout k y x i
  have val : (other n k i).val = index n k i.val := rfl
  by_cases hi : i.val < n
  · have t : (other n k i).val = n+k+i.val := by rw [val,index,if_pos hi]
    rw [layout,dif_neg (by omega),dif_pos (by omega),layout,dif_pos hi]
    exact congrArg y (Fin.ext (show (other n k i).val-(n+k) = i.val by omega))
  · by_cases hj : n+k ≤ i.val
    · have t : (other n k i).val = i.val-(n+k) := by rw [val,index,if_neg hi,if_pos hj]
      rw [layout,dif_pos (by omega),layout,dif_neg hi,dif_pos hj]
      exact congrArg x (Fin.ext t)
    · have t : other n k i = i := Fin.ext (by rw [val,index,if_neg hi,if_neg hj])
      simp [t,layout,hi,hj]

variable (P : Program n k) (out : Fin n → Fin (n+k)) (sign : Fin (n+k))

def query := lower (P.oracle le_rfl out)

def word : Circuit (n+k+n) :=
  Source.phaseWord P (Nat.le_add_right _ n) sign ++ query P out ++
    CliffordT.place (exchange n k).toEmbedding (query P out)

theorem price : (word P out sign).length ≤ 90*k+2*n+1 := by
  rw [word,List.length_append,List.length_append,CliffordT.place_length,
    Source.phaseWord_price,query,P.oracle_gates]
  have := P.cost_le
  omega

noncomputable section

def ket (k : ℕ) (x y : Bits n) := EuclideanSpace.basisFun _ ℂ (layout k x y)

theorem reindex_ket (k : ℕ) (x y : Bits n) :
    Digit.reindex (exchange n k).symm (ket k x y) = ket k y x := by
  ext u
  rw [Digit.reindex_apply,ket,ket,EuclideanSpace.basisFun_apply,EuclideanSpace.basisFun_apply,
    PiLp.single_apply,PiLp.single_apply]
  have eq : u ∘ (exchange n k).symm = layout k x y ↔ u = layout k y x := by
    rw [← swapped x y]
    exact (Digit.packets (exchange n k)).symm_apply_eq
  simp only [eq]

def zero (n : ℕ) : Bits n := fun _ => false

theorem phase_ket (x : Bits n) :
    eval (Source.phaseWord P (Nat.le_add_right _ n) sign) (ket k x (zero n)) =
      factor (P.values x sign) • ket k x (zero n) := by
  have h : n ≤ n+k+n := by omega
  have eq : ket k x (zero n) =
      Source.embed h (EuclideanSpace.basisFun _ ℂ x) := by
    rw [Source.embed_basis,ket]
    congr 1
    funext i
    simp [Source.pad,layout,zero]
  rw [eq,Source.phaseWord_basis]
  cases P.values x sign <;> simp [factor]

theorem transfer (x y : Bits n) (enc : P.answer out x = y) (dec : P.answer out y = x) :
    eval (word P out sign) (ket k x (zero n)) =
      factor (P.values x sign) • ket k (zero n) y := by
  have a : P.addAnswer out x (zero n) = y := by
    funext i
    simp [Program.addAnswer,zero,enc]
  have b : P.addAnswer out y x = zero n := by
    funext i
    simp [Program.addAnswer,zero,dec]
  have action (u v : Bits n) : eval (query P out) (ket k u v) =
      ket k u (P.addAnswer out u v) := P.oracle_basis le_rfl out u v
  rw [word,eval_append,eval_append,phase_ket,map_smul,action,a,map_smul]
  apply congrArg
  apply (Digit.reindex (exchange n k).symm).injective
  rw [Digit.permuted,reindex_ket,reindex_ket,action,b]

end
end Involution
end Fourier.CliffordT.Boolean
