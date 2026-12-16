import Fourier.BooleanBatch

/-!
# Nested public loops with dependent tape lengths

An invocation computes its own terminal address. The recursion retains
the address together with all new references, so the caller does not
need to pad each invocation to its worst-case cost.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic

structure Emission (α : Type) (n k : ℕ) where
  last : ℕ
  ge : k ≤ last
  ports : Ports α n last

structure Loop (α : Type) (n k : ℕ) where
  make : ℕ → {l : ℕ} → k ≤ l → Program n l → Emission α n l
  keeps : ∀ i {l} (h : k ≤ l) (P : Program n l), Keeps P (make i h P).ports.tape

namespace Loop
variable {α : Type} {n k : ℕ} (L : Loop α n k) (P : Program n k) (z : Fin (n+k))

def compile : ℕ → Emission (ℕ × α) n k
  | 0 => ⟨k,le_rfl,P,fun _ => z⟩
  | i+1 =>
    let p := compile i
    let q := L.make i p.ge p.ports.tape
    ⟨q.last,p.ge.trans q.ge,q.ports.tape,fun j =>
      if j.1 = i then q.ports.output j.2 else lift q.ge (p.ports.output j)⟩

theorem compile_keeps (m : ℕ) : Keeps P (L.compile P z m).ports.tape := by
  induction m with
  | zero => exact keeps_refl _
  | succ m ih =>
    let p := L.compile P z m
    exact ih.trans (L.keeps m p.ge p.ports.tape) p.ge

theorem compile_size {m c : ℕ}
    (cost : ∀ i < m, ∀ {l} (h : k ≤ l) (Q : Program n l), (L.make i h Q).last ≤ l+c) :
    (L.compile P z m).last ≤ k+m*c := by
  induction m with
  | zero => simp [compile]
  | succ m ih =>
    let p := L.compile P z m
    rw [Nat.succ_mul,←add_assoc]
    exact (cost m (by omega) p.ge p.ports.tape).trans (Nat.add_le_add_right
      (ih (fun i hi => cost i (by omega))) _)

theorem compile_correct {m : ℕ} (x : Bits n) (spec : ℕ → (α → Bool) → Prop)
    (localSpec : ∀ i < m, ∀ {l} (le : k ≤ l) (Q : Program n l),
      Keeps P Q → spec i ((L.make i le Q).ports.bits x))
    (i : ℕ) (hi : i < m) :
    spec i (fun a => (L.compile P z m).ports.bits x (i,a)) := by
  induction m generalizing i with
  | zero => omega
  | succ m ih =>
    let p := L.compile P z m
    let q := L.make m p.ge p.ports.tape
    have keep : Keeps p.ports.tape q.ports.tape := L.keeps _ _ _
    by_cases eq : i = m
    · subst i
      have e : (fun a => (L.compile P z (m+1)).ports.bits x (m,a)) = q.ports.bits x := by
        funext a
        change q.ports.tape.values x (if m = m then q.ports.output a else _) = _
        rw [if_pos rfl]; rfl
      rw [e]
      exact localSpec m (by omega) _ _ (L.compile_keeps P z m)
    · have e : (fun a => (L.compile P z (m+1)).ports.bits x (i,a)) =
          (fun a => p.ports.bits x (i,a)) := by
        funext a
        change q.ports.tape.values x (if i = m then q.ports.output a else
          lift q.ge (p.ports.output (i,a))) = _
        rw [if_neg eq]
        exact keep.use _ x _
      rw [e]
      exact ih (fun j hj => localSpec j (by omega)) i (by omega)

end Loop
end Fourier.CliffordT.Boolean.Arithmetic
