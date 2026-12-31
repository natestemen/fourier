import Fourier.StaircaseExchangeWriterCorners

/-!
# Computing, applying and erasing one ribbon sign

A separate Boolean job computes the parity into one clean wire.
The wire is erased after the Z. The forward writer computes the
new field while retaining the old field. The inverse writer then
clears the old field using the new value.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Exterior.Batch OpenRun.Padding

structure Signed (n : ℕ) where
  source : ℕ
  target : ℕ
  old : Fin source ↪ Fin n
  new : Fin target ↪ Fin n
  bit : Fin 1 ↪ Fin n
  enter : OpenRun.Padding.Writer old
  leave : OpenRun.Padding.Writer new
  fee : OpenRun.Padding.Writer bit

namespace Signed
variable {n : ℕ} (A : Signed n)

def program := A.fee.circuit ++ [.phase (A.bit 0) .z] ++ reverse A.fee.circuit ++
    A.leave.exchange A.enter

def size := A.enter.job.size + A.leave.job.size + 2*A.fee.job.size

theorem gates : A.program.length ≤ 30*A.size + A.source + A.target + 3 := by
  have := A.leave.exchange_cost A.enter
  have := A.fee.gates
  simp only [program,size,List.length_append,List.length_cons,List.length_nil,reverse_length]
  omega

theorem z (i : Fin n) (x : Bits n) (k : ℕ) (eq : x i = decide (k%2 = 1)) :
    eval [.phase i .z] (ket x) = (-1:ℂ)^k • ket x := by
  have parity : (-1:ℂ)^k = if x i then -1 else 1 := by
    conv_lhs => rw [← Nat.mod_add_div k 2,pow_add,pow_mul]
    have := Nat.mod_lt k (by decide : 0 < 2)
    rcases (show k%2 = 0 ∨ k%2 = 1 by omega) with h|h <;> simp [eq,h]
  rw [parity]
  ext b
  simp only [eval_cons,eval_nil,Gate.phase_apply,ket,EuclideanSpace.basisFun_apply,
    PiLp.single_apply,PiLp.smul_apply,smul_eq_mul,Phase.value]
  by_cases e : b = x <;> simp [e]

def Computes (x y : Bits n) (k : ℕ) :=
  (∃ u, A.leave.From x u ∧ A.enter.From y u) ∧
  (∃ v, A.fee.From x v ∧ v (A.bit 0) = decide (k%2 = 1))

theorem run {x y : Bits n} {k : ℕ} (h : A.Computes x y k) :
    eval A.program (ket x) = (-1:ℂ)^k • ket y := by
  obtain ⟨⟨u,e,g⟩,v,f,b⟩ := h
  rw [program,eval_append,eval_append,eval_append,eval_reverse,A.fee.from_at f,z _ _ _ b,
    map_smul,← A.fee.from_at f,LinearIsometryEquiv.symm_apply_apply,map_smul,
    A.leave.between A.enter e g]

/-- Tests only on the two original strings. Neither the parity flag
nor the simultaneous old and new data need witness labels. -/
theorem computes_of_answers {x y : Bits n} {k : ℕ}
    (apart : ∀ i j, A.old i ≠ A.new j)
    (v : Writer.Vacancy A.old A.new x y)
    (forward : A.leave.Result x (y ∘ A.new)) (backward : A.enter.Result y (x ∘ A.old))
    (blank : x ∘ A.bit = fun _ => false)
    (parity : A.fee.Result x (fun _ => decide (k%2 = 1))) :
    A.Computes x y k :=
  ⟨A.enter.together A.leave apart v backward forward,
    _,A.fee.from_fill blank parity,fill_apply _ _ _ _⟩

end Signed
end Fourier.Staircase.Exchange.Hardware
