import Fourier.StaircaseSwitch

/-! Column of the order-qubit reflection, including the work wires. -/

noncomputable section
namespace Fourier.Staircase.Switch
open CliffordT Rotation Boolean Boolean.Arithmetic Boolean.Arithmetic.Cordic Synthesis
open scoped Classical

variable {n m j k : ℕ}

def ket (m : ℕ) (x : Bits n) (b : Bool) : State (n+m+1) :=
  EuclideanSpace.basisFun _ ℂ (join (fresh m x) (fun _ => b))

theorem join_eq {w v : Bits m} {b c : Bits 1} :
    join w b = join v c ↔ w = v ∧ b 0 = c 0 := by
  constructor
  · intro e
    have h := congrArg Rotation.split e
    rw [split_join,split_join] at h
    exact ⟨(Prod.mk.inj h).1,congrFun (Prod.mk.inj h).2 _⟩
  · rintro ⟨rfl,h⟩
    have : b = c := funext fun i => by rw [Subsingleton.elim i 0,h]
    rw [this]

theorem ket_at (w : Bits (n+m)) (x : Bits n) (b : Bool) (v : Bits 1) :
    ket m x b (join w v) = if w = fresh m x ∧ v 0 = b then 1 else 0 := by
  simp only [ket,EuclideanSpace.basisFun_apply,PiLp.single_apply,join_eq]

private theorem idle {v : Bits m} {ψ : State (m+1)} (i : Fin m) (h : pair v ψ = 0) :
    pair v (eval (sign i) ψ) = 0 := by
  ext b
  rw [sign_pair,h]
  simp

variable (K : Routine) (i : Fin n) (p : Program n k) (A B : Word (2*j) (n+k)) (t : ℕ)

private theorem zero_pair {v : Bits (n+tapeSize k j (angleBits t))}
    {ψ : State (n+tapeSize k j (angleBits t)+1)} (h : pair v ψ = 0) :
    pair v (ideal i p A B t ψ) = 0 := by
  change pair v (Probability.goal p (i.castAdd k) A B (angleBits t)
    (eval (sign (i.castAdd (tapeSize k j (angleBits t)))) ψ)) = 0
  rw [Probability.goal,Rotation.ideal,pair_direct,idle _ h,map_zero]

def leading (en b : Bool) (d : ℕ) : ℂ :=
  if en then ((if b then -((d : ℝ)⁻¹) else (d : ℝ)⁻¹ : ℝ) : ℂ) else 1

def crossing (en : Bool) (d : ℕ) : ℂ :=
  if en then (Fourier.Word.mix d : ℂ) else 0

include K in
theorem column (x : Bits n) {d : ℕ} (hd : 0 < d)
    (ha : read p A x = 1) (hb : read p B x = d^2) (b : Bool) :
    let u := tapeSize k j (angleBits t)
    ideal i p A B t (ket u x b) =
      leading (x i) b d • ket u x b + crossing (x i) d • ket u x (!b) := by
  let u := tapeSize k j (angleBits t)
  apply pair_ext
  intro w
  by_cases hw : w = fresh u x
  · subst w
    ext z
    rw [row i p A B t K x hd ha hb]
    simp only [pair_apply,PiLp.add_apply,PiLp.smul_apply,smul_eq_mul,ket_at,
      CliffordT.flip_self,u,true_and]
    cases x i <;> cases z 0 <;> cases b <;> simp [leading,crossing]
  · have hz : pair w (ket u x b) = 0 := by
      ext z
      simp [ket_at,hw]
    rw [zero_pair _ _ _ _ _ hz]
    ext z
    simp [ket_at,show w ≠ fresh (tapeSize k j (angleBits t)) x from hw]

end Fourier.Staircase.Switch
