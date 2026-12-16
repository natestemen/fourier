import Fourier.LookupCircuit

/-!
# Appending an indexed family of Boolean programs

The family may read all the preceding tape, while each invocation can
write only new wires. Results have an arbitrary public field type.
Using reference maps, an inner batch can hand whole banks of words to
an outer one without generating any physical copy gates.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic

structure Ports (α : Type) (n k : ℕ) where
  tape : Program n k
  output : α → Fin (n+k)

def Ports.bits {α : Type} {n k : ℕ} (p : Ports α n k) (x : Bits n) :=
  p.tape.values x ∘ p.output

structure Batch (α : Type) (n k : ℕ) where
  endAt : ℕ → ℕ → ℕ
  ge : ∀ i l, l ≤ endAt i l
  make : (i : ℕ) → {l : ℕ} → k ≤ l → Program n l → Ports α n (endAt i l)
  keeps : ∀ i {l} (h : k ≤ l) (Q : Program n l), Keeps Q (make i h Q).tape

namespace Batch
variable {α : Type} {n k : ℕ} (A : Batch α n k) (P : Program n k) (z : Fin (n+k))

def size : ℕ → ℕ
  | 0 => k
  | i+1 => A.endAt i (size i)

theorem size_ge (m : ℕ) : k ≤ A.size m := by
  induction m with
  | zero => exact le_rfl
  | succ m ih => exact ih.trans (A.ge _ _)

theorem size_le {m c : ℕ} (cost : ∀ i < m, ∀ l, A.endAt i l ≤ l+c) :
    A.size m ≤ k + m*c := by
  induction m with
  | zero => simp [size]
  | succ m ih =>
    rw [size,Nat.succ_mul,←add_assoc]
    exact (cost m (by omega) _).trans (Nat.add_le_add_right
      (ih (fun i hi => cost i (by omega))) _)

def compile : (m : ℕ) → Ports (ℕ × α) n (A.size m)
  | 0 => ⟨P,fun _ => z⟩
  | i+1 =>
    let p := compile i
    let q := A.make i (A.size_ge i) p.tape
    ⟨q.tape,fun j => if j.1 = i then q.output j.2 else lift (A.ge i _) (p.output j)⟩

theorem compile_keeps (m : ℕ) : Keeps P (A.compile P z m).tape := by
  induction m with
  | zero => exact keeps_refl _
  | succ m ih => exact ih.trans (A.keeps m (A.size_ge m) _) (A.size_ge m)

theorem compile_correct {m : ℕ} (x : Bits n) (spec : ℕ → (α → Bool) → Prop)
    (localSpec : ∀ i < m, ∀ {l} (le : k ≤ l) (Q : Program n l),
      Keeps P Q → spec i ((A.make i le Q).bits x))
    (i : ℕ) (hi : i < m) :
    spec i (fun a => (A.compile P z m).bits x (i,a)) := by
  induction m generalizing i with
  | zero => omega
  | succ m ih =>
    let p := A.compile P z m
    let q := A.make m (A.size_ge m) p.tape
    have keep : Keeps p.tape q.tape := A.keeps _ _ _
    by_cases eq : i = m
    · subst i
      have e : (fun a => (A.compile P z (m+1)).bits x (m,a)) = q.bits x := by
        funext a
        change q.tape.values x (if m = m then q.output a else _) = _
        rw [if_pos rfl]; rfl
      rw [e]
      exact localSpec m (by omega) _ _ (A.compile_keeps P z m)
    · have e : (fun a => (A.compile P z (m+1)).bits x (i,a)) =
          (fun a => p.bits x (i,a)) := by
        funext a
        change q.tape.values x (if i = m then q.output a else
          lift (A.ge m _) (p.output (i,a))) = _
        rw [if_neg eq]
        exact keep.use _ x _
      rw [e]
      exact ih (fun j hj => localSpec j (by omega)) i (by omega)

end Batch
end Fourier.CliffordT.Boolean.Arithmetic
