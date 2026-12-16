import Fourier.DigitUniformity

/-!
# A bank of disjoint factorial digits

The controls of any other digit may share the same group-size register,
but may not depend on a digit being prepared. The row identity allows
arbitrary spectator amplitudes. The tape is recycled across the bank.
-/

namespace Fourier.CliffordT.Digit
open Rotation Synthesis

variable {n m : ℕ} {ι : Type*}

namespace Request

def Separate (q r : Request n m) : Prop :=
  (∀ i j, q.digit i ≠ r.digit j) ∧ (∀ i j, q.digit i ≠ r.limit j)

variable {q r : Request n m}

theorem Separate.initial (h : q.Separate r) : q.Independent r.initial := by
  intro x i
  have e : r.ready m (flip (q.digit i) x) ↔ r.ready m x := by
    simp only [ready,flip_other (h.1 i _).symm]
  simp only [Request.initial,e]

theorem Separate.uniform (h : q.Separate r) : q.Independent r.uniform := by
  intro x i
  have e : flip (q.digit i) x ∘ r.digit = x ∘ r.digit :=
    funext fun j => flip_other (h.1 i j).symm _
  have t : flip (q.digit i) x ∘ r.limit = x ∘ r.limit :=
    funext fun j => flip_other (h.2 i j).symm _
  simp only [Request.uniform,rank,range,groupSize,e,t]

theorem Independent.mul {F G : Bits n → ℂ} (h : q.Independent F) (g : q.Independent G) :
    q.Independent (fun x => F x * G x) := fun x i => congrArg₂ _ (h x i) (g x i)

end Request

namespace Batch

variable (q : ι → Request n m) (K : Routine) (p : ℕ)

def word (is : List ι) := flatten (fun i => (q i).circuit K p) is
noncomputable def goal (is : List ι) := product (fun i => (q i).exactDigit p) is

theorem certified (is : List ι) :
    Block n (scratch m p) (word q K p is) (goal q p is)
      (is.length * tol p) (is.length * digitCost K m p) :=
  collect (fun i => (q i).certified K p) is

noncomputable section

def factor (g : Request n m → Bits n → ℂ) (is : List ι) (x : Bits n) :=
  (is.map (fun i => g (q i) x)).prod

theorem factor_cons (g : Request n m → Bits n → ℂ) (i : ι) (is : List ι) (x : Bits n) :
    factor q g (i::is) x = g (q i) x * factor q g is x := rfl

theorem independent (g : Request n m → Bits n → ℂ) (is : List ι) (r : Request n m)
    (h : ∀ j ∈ is, r.Independent (g (q j))) : r.Independent (factor q g is) := by
  intro x i
  exact congrArg List.prod (List.map_congr_left (fun j hj => h j hj _ _))

theorem exact_all (is : List ι) (nodup : is.Nodup)
    (sep : ∀ i j, i ≠ j → (q i).Separate (q j))
    (ψ : State (n+scratch m p+1)) (z : Bool) (F : Bits n → ℂ)
    (spectator : ∀ i ∈ is, (q i).Independent F)
    (start : ∀ x, sample (scratch m p) ψ x z = factor q Request.initial is x * F x) (x : Bits n) :
    sample (scratch m p) (goal q p is ψ) x z = factor q Request.uniform is x * F x := by
  induction is generalizing F x with
  | nil => exact start x
  | cons i is ih =>
    obtain ⟨hi,nd⟩ := List.nodup_cons.mp nodup
    let G := fun y => (q i).initial y * F y
    have hg : ∀ j ∈ is, (q j).Independent G := by
      intro j hj
      have ne : j ≠ i := fun e => hi (e ▸ hj)
      exact (sep j i ne).initial.mul (spectator _ (List.mem_cons_of_mem _ hj))
    have hinit (y : Bits n) : sample (scratch m p) ψ y z = factor q Request.initial is y * G y := by
      rw [start,factor_cons]
      unfold G
      ring
    let J := fun y => factor q Request.uniform is y * F y
    have hj : (q i).Independent J :=
      (independent q _ is _ (fun j hj => (sep i j (by rintro rfl; contradiction)).uniform)).mul
        (spectator i (List.mem_cons_self ..))
    have he (y : Bits n) : sample (scratch m p) (goal q p is ψ) y z = (q i).initial y * J y := by
      rw [ih nd G hg hinit]
      unfold G J
      ring
    change sample _ ((q i).exactDigit p (goal q p is ψ)) x z = _
    rw [Request.exact_uniform _ _ _ _ J hj he,factor_cons,mul_assoc]

end
end Batch
end Fourier.CliffordT.Digit
