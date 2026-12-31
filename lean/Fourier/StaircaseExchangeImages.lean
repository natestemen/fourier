import Fourier.StaircaseExchangeExpansion

/-!
# Physical open sweeps on the invocation's coherent images

The decomposition may change with the input. The gate word, immutable
sector controls, and wire placement stay fixed. Each local check is on
one cell; the pending term needs only its register description.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open CliffordT Budget

variable {N n c q p r k : ℕ} {P : Machine.Program} {req : Requests N n}
    {A B : Point N n}

namespace Array.Panel
variable {ι : Type} [Fintype ι] {E : ι → Type}
    [∀ i, NormedAddCommGroup (E i)] [∀ i, NormedSpace ℂ (E i)]
    {R : Control E n} (L : Panel R c q) {gs : Slot → Circuit n}

/-- Both ends of one open sweep, before taking any adjoint. -/
def Images (A B : Point N n) : Prop :=
  ∀ ψ, ∃ (e : L.Ends) (x : L.Source),
    A.view ψ = R.pack (L.beginAt e x) ∧ B.view ψ = R.pack (L.endAt e (L.forward x))

def forwardSlot (h : L.Images A B) (ok : R.Checks gs (order c q) (tol (localBits N p r))) :
    CliffordT.Slot A.view B.view where
  word := emit gs (order c q)
  error := ((2*c*q : ℕ):ℝ)*tol (localBits N p r)
  nonneg := mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  clean ψ := by
    obtain ⟨e,x,left,right⟩ := h ψ
    have a := L.emit_error ok (tol_nonneg _) e x
    rw [← left,← right,A.view.norm_map] at a
    rw [dist_eq_norm];exact a

def backwardSlot (h : L.Images A B) (ok : R.Checks gs (order c q) (tol (localBits N p r))) :
    CliffordT.Slot B.view A.view where
  word := reverse (emit gs (order c q))
  error := ((2*c*q : ℕ):ℝ)*tol (localBits N p r)
  nonneg := mul_nonneg (Nat.cast_nonneg _) (tol_nonneg _)
  clean ψ := by
    rw [eval_reverse,← (eval (emit gs (order c q))).isometry.dist_eq,
      LinearIsometryEquiv.apply_symm_apply,dist_comm]
    exact (L.forwardSlot h ok).clean ψ

theorem emit_piece (h : L.Images A B) (ok : R.Checks gs (order c q) (tol (localBits N p r)))
    (run : Machine.Run P A.pc B.pc ((emit gs (order c q)).map Machine.token) k) :
    Fragment P req p r A B [] (emit gs (order c q)) (2*(c*q)) k 0 := by
  rw [← Nat.mul_assoc]
  exact .localOp (L.forwardSlot h ok) run le_rfl

theorem read_piece (h : L.Images A B) (ok : R.Checks gs (order c q) (tol (localBits N p r)))
    (run : Machine.Run P B.pc A.pc ((reverse (emit gs (order c q))).map Machine.token) k) :
    Fragment P req p r B A [] (reverse (emit gs (order c q))) (2*(c*q)) k 0 := by
  rw [← Nat.mul_assoc]
  exact .localOp (L.backwardSlot h ok) run le_rfl

end Array.Panel

namespace Pending.Packet
variable {η : Type} [Fintype η] (s : Packet η n c q)

def Images (A B : Point N n) : Prop :=
  ∀ ψ, ∃ u : Packet η n c q, s.wires = u.wires ∧ A.view ψ = u.before ∧ B.view ψ = u.after

def signSlot (h : s.Images A B) : CliffordT.Slot A.view B.view where
  word := s.circuit
  error := 0
  nonneg := le_rfl
  clean ψ := by
    obtain ⟨u,w,l,r⟩ := h ψ
    have eq : s.circuit = u.circuit := by rw [circuit,circuit,w]
    rw [l,r,eq,u.exact,dist_self,zero_mul]

theorem sign_piece (h : s.Images A B)
    (run : Machine.Run P A.pc B.pc (s.circuit.map Machine.token) k) :
    Fragment P req p r A B [] s.circuit 0 k 0 :=
  .localOp (s.signSlot h) run (by simp [signSlot])

end Pending.Packet
end Fourier.Staircase.Exchange
