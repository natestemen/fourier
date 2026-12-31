import Fourier.StaircaseProfileParity

/-!
# Literal Z gates for signed bank preparation
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Parity
open CliffordT CliffordT.Rotation CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Compare Equiv Young Strip

variable {m n k s : ℕ}

def z (k : ℕ) (i : Fin n) : Gate (n+k+1) := .phase (i.castAdd k).castSucc .z

theorem z_at (x : Bits n) (k : ℕ) (i : Fin n) :
    (z k i).unitary (Digit.ket k x false) =
      ((-1:ℂ)^(x i).toNat) • Digit.ket k x false := by
  let a := join (fresh k x) (fun _ => false)
  have e : a (i.castAdd k).castSucc = x i := by simp [a,fresh]
  have f := Source.phase_basis a (i.castAdd k).castSucc
  rw [e] at f
  have b : Digit.ket k x false = EuclideanSpace.basisFun _ ℂ a := by
    rw [EuclideanSpace.basisFun_apply]
    rfl
  rw [b,z,f]
  cases h : x i <;> simp

theorem sequence (x : Bits n) (k : ℕ) (f : Fin s → Fin n) (l : List (Fin s)) :
    eval (l.map fun j => z k (f j)) (Digit.ket k x false) =
      (l.map fun j => (-1:ℂ)^(x (f j)).toNat).prod • Digit.ket k x false := by
  induction l with
  | nil => simp
  | cons j js ih =>
    rw [List.map_cons,List.map_cons,List.prod_cons,eval_cons,z_at,map_smul,ih,smul_smul]

private theorem first (w : Bits (m+1)) :
    (-1:ℂ)^(w 0).toNat = (-1:ℂ)^value w := by
  rw [value_first,pow_add,pow_mul]
  norm_num

private theorem second (w : Bits (m+2)) :
    (-1:ℂ)^(w 1).toNat = (-1:ℂ)^(value w/2) := by
  have v : value w/2 = value (w ∘ Fin.succ) := by
    rw [value_first]
    cases h : w 0 <;> simp
    omega
  rw [v]
  exact first (w ∘ Fin.succ)

variable (a : Digit.Bank n (m+2) s)

def stripe (k : ℕ) : Circuit (n+k+1) :=
  z k (a.sizeWord 1) :: (List.finRange s).map (fun j => z k (a.slots (j,0)))

def signWord (k : ℕ) : Orientation → Circuit (n+k+1)
  | .horizontal => []
  | .vertical => stripe a k

theorem stripe_length (k : ℕ) (d : Orientation) :
    (signWord a k d).length ≤ s+1 := by cases d <;> simp [signWord,stripe]

theorem action (x : Bits n) (k : ℕ) :
    eval (stripe a k) (Digit.ket k x false) =
      ((-1:ℂ)^(value (x ∘ a.sizeWord)/2) *
        ∏ i, (-1:ℂ)^(a.request i).rank x) • Digit.ket k x false := by
  rw [stripe,eval_cons,z_at,map_smul,sequence x k (fun j => a.slots (j,0)),smul_smul,
    ← List.ofFn_eq_map,List.prod_ofFn]
  congr 2
  · exact second (x ∘ a.sizeWord)
  · exact Finset.prod_congr rfl fun i _ => first (x ∘ (a.request i).digit)

theorem signed (x : Bits n) (k : ℕ) (size : value (x ∘ a.sizeWord) = a.size x)
    (g : GroupN (a.size x)) (d : Orientation) :
    eval (signWord a k d) (Digit.ket k (a.encode x g) false) =
      (d.character g : ℂ) • Digit.ket k (a.encode x g) false := by
  cases d with
  | horizontal => simp [Orientation.character,signWord]
  | vertical =>
    have e : a.encode x g ∘ a.sizeWord = x ∘ a.sizeWord :=
      funext fun j => a.outside_encode x g _ (by rintro ⟨i,h⟩;exact a.apart _ _ h.symm)
    rw [signWord,action,e,size,Orientation.character,Complex.ofReal_intCast,
      padded g (a.size_le x)]
    simp only [Digit.Bank.encode_rank]
    rfl

end Fourier.Staircase.Profile.Parity
