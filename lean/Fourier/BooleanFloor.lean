import Fourier.BooleanSigned

/-!
# Signed floor division with one unsigned restoring divider

For a negative dividend x and positive divisor d, the two's complement
of the desired Euclidean quotient is obtained by complementing both
ends of an unsigned division: floor(x/d) = -1-floor((-1-x)/d).
No branch-dependent loop, correction comparison or extra division is
needed. Zero divisors still give total reversible Boolean circuits.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Signed
open Compare
variable {n k w : ℕ} (P : Program n k) (z : Fin (n+k)) (u v : Word (w+1) (n+k))

def floorEnd (k d : ℕ) := Division.size (k+d) d d + d

theorem floor_ge (k d : ℕ) : k ≤ floorEnd k d :=
  ((Nat.le_add_right k d).trans (Division.size_ge _ _ _)).trans (Nat.le_add_right _ _)

theorem floor_size (k d : ℕ) : floorEnd k d ≤ k + 16*d^2+3*d := by
  unfold floorEnd
  nlinarith only [Division.size_le (k+d) d d]

def floorWord : Bundle n (floorEnd k (w+1)) (w+1) :=
  let c := u (Fin.last w)
  let t := toggle P c (w+1) u
  let h := Nat.le_add_right k (w+1)
  let q := Division.divide t.program (lift h ∘ v) (lift h z) (w+1) t.digits
  let e := h.trans (Division.size_ge (k+(w+1)) (w+1) (w+1))
  toggle q.tape (lift e c) (w+1) q.quot

theorem floor_keeps : Keeps P (floorWord P z u v).program :=
  ((toggle_keeps P (u (Fin.last w)) u).trans (Division.keeps _ _ _ _)
    (Nat.le_add_right _ _)).trans (toggle_keeps _ _ _)
    ((Nat.le_add_right _ _).trans (Division.size_ge _ _ _))

theorem floor_mod (x : Bits n) (hz : P.values x z = false) (hv : 0 < read P v x) :
    ((floorWord P z u v).number x:ℤ) ≡ get P u x / (read P v x:ℤ) [ZMOD 2^(w+1)] := by
  let c := u (Fin.last w)
  let t := toggle P c (w+1) u
  let h := Nat.le_add_right k (w+1)
  let q := Division.divide t.program (lift h ∘ v) (lift h z) (w+1) t.digits
  let e := h.trans (Division.size_ge (k+(w+1)) (w+1) (w+1))
  let y := floorWord P z u v
  have ht : Keeps P t.program := toggle_keeps _ _ _
  have hq : Keeps P q.tape := ht.trans (Division.keeps _ _ _ _) h
  have b₁ := toggle_read P c u x
  have b₂ := toggle_read q.tape (lift e c) q.quot x
  change (if P.values x c then t.number x + read P u x + 1 = 2^(w+1)
    else t.number x = read P u x) at b₁
  change (if q.tape.values x (lift e c) then y.number x + q.Q x + 1 = 2^(w+1)
    else y.number x = q.Q x) at b₂
  rw [hq.use] at b₂
  have hv' : 0 < read t.program (lift h ∘ v) x := by rw [ht.read]; exact hv
  have hdiv : t.number x / read P v x = q.Q x := by
    have eq := (Division.correct _ _ _ t.digits x ((ht.use h x z).trans hz) hv').1
    rw [ht.read] at eq
    exact eq
  have xi : get P u x = (read P u x:ℤ) - 2^(w+1)*(P.values x c).toNat := code _
  change (y.number x:ℤ) ≡ _ [ZMOD 2^(w+1)]
  cases ec : P.values x c
  · rw [ec,if_neg (by decide : ¬false = true)] at b₁ b₂
    rw [ec,Bool.toNat_false,Nat.cast_zero,mul_zero,sub_zero] at xi
    rw [b₂,←hdiv,b₁,xi,Int.natCast_div]
  · rw [ec,if_pos rfl] at b₁ b₂
    rw [ec,Bool.toNat_true,Nat.cast_one,mul_one] at xi
    have e₁ : (t.number x:ℤ) + read P u x + 1 = 2^(w+1) := by exact_mod_cast b₁
    have e₂ : (y.number x:ℤ) + q.Q x + 1 = 2^(w+1) := by exact_mod_cast b₂
    have neg : get P u x < 0 := by omega
    have eq : -get P u x - 1 = (t.number x:ℤ) := by omega
    have div : get P u x / (read P v x:ℤ) = -((q.Q x:ℤ)+1) := by
      rw [show _ / _ = _ from Int.ediv_of_neg_of_pos neg (show 0 < (read P v x:ℤ) by exact_mod_cast hv),eq,
        ←Int.natCast_div,hdiv]
    rw [div,Int.modEq_iff_dvd]
    exact ⟨-1,by omega⟩

theorem floor_correct (x : Bits n) (hz : P.values x z = false) (hv : 0 < read P v x)
    (fit : Fits w (get P u x / (read P v x:ℤ))) :
    get (floorWord P z u v).program (floorWord P z u v).digits x =
      get P u x / (read P v x:ℤ) :=
  unique (range _) fit ((residue _).trans (floor_mod P z u v x hz hv))

end Fourier.CliffordT.Boolean.Arithmetic.Signed
