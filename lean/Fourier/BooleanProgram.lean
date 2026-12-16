import Fourier.CliffordToffoli

/-!
# Straight-line Boolean programs and reversible evaluation

At instruction k the available wires are exactly the inputs and the first
k saved results. The type of an instruction prevents a forward reference.
Repeated operands are allowed, including the degenerate AND, for which a
CNOT suffices. Each new result gets one fresh tape bit. The tape need
only be clean at the start, and higher addresses can be in any state.
-/

namespace Fourier.CliffordT.Reversible

variable {N : ℕ}

theorem execute_append (a b : List (Reversible N)) (w : Bits N) :
    execute (a ++ b) w = execute b (execute a w) := List.foldl_append

@[simp] theorem execute_cons (g : Reversible N) (gs : List (Reversible N)) (w : Bits N) :
    execute (g :: gs) w = execute gs (g.update w) := rfl

@[simp] theorem execute_nil (w : Bits N) : execute [] w = w := rfl

theorem execute_reverse (gs : List (Reversible N)) (w : Bits N) :
    execute gs.reverse (execute gs w) = w := by
  induction gs generalizing w with
  | nil => rfl
  | cons g gs ih => simp only [List.reverse_cons,execute_append,execute_cons,
      execute_nil,ih,update_update]

def bill (gs : List (Reversible N)) : ℕ := (gs.map price).sum

@[simp] theorem bill_append (a b : List (Reversible N)) :
    bill (a ++ b) = bill a + bill b := by simp [bill]

@[simp] theorem bill_reverse (a : List (Reversible N)) : bill a.reverse = bill a := by
  simp [bill]

theorem bill_eq_length (gs : List (Reversible N)) : bill gs = (lower gs).length :=
  (lower_length gs).symm

theorem cx_target {c t : Fin N} (ne : c ≠ t) (w : Bits N) :
    (Reversible.cx c t ne).update w t = (w t ^^ w c) := by
  cases h : w c <;> simp [update,controlledFlip,h]

theorem cx_other {c t i : Fin N} (ne : c ≠ t) (hi : i ≠ t) (w : Bits N) :
    (Reversible.cx c t ne).update w i = w i := by
  cases h : w c <;> simp [update,controlledFlip,h,hi]

/-- The executable simulator materializes the current register, so later
controls do not repeatedly evaluate a chain of functional updates. -/
def target : Reversible N → Fin N
  | .x i | .cx _ i _ | .ccx _ _ i _ _ _ => i

theorem update_other (g : Reversible N) (w : Bits N) (i : Fin N) (ne : i ≠ g.target) :
    g.update w i = w i := by
  cases g with
  | x t => exact flip_other ne _
  | cx c t sep => exact cx_other sep ne _
  | ccx a b t _ _ _ =>
    change i ≠ t at ne
    simp [update,doubleFlip,ite_apply,ne]

def writeVector (w : Vector Bool N) (g : Reversible N) : Vector Bool N :=
  w.set g.target.val (g.update (fun i => w[i.val]) g.target) g.target.isLt

theorem writeVector_apply (w : Vector Bool N) (g : Reversible N) (i : Fin N) :
    (writeVector w g)[i.val] = g.update (fun j => w[j.val]) i := by
  rw [writeVector,Vector.getElem_set]
  split
  · next he => rw [Fin.ext he]
  · next ne => exact (update_other g (fun j => w[j.val]) i (fun e => ne (congrArg Fin.val e.symm))).symm

def simulate (gs : List (Reversible N)) (w : Bits N) : Vector Bool N :=
  gs.foldl writeVector (Vector.ofFn w)

theorem simulate_correct (gs : List (Reversible N)) (w : Bits N) (i : Fin N) :
    (simulate gs w)[i.val] = execute gs w i := by
  have aux (vs : Vector Bool N) :
      (gs.foldl writeVector vs)[i.val] = execute gs (fun j => vs[j.val]) i := by
    induction gs generalizing vs with
    | nil => rfl
    | cons g gs ih =>
      rw [List.foldl_cons,execute_cons,ih]
      exact congrArg (fun z => execute gs z i) (funext (writeVector_apply vs g))
  rw [simulate,aux]
  exact congrArg (fun z => execute gs z i) (funext fun j => Vector.getElem_ofFn j.isLt)

end Fourier.CliffordT.Reversible

namespace Fourier.CliffordT.Boolean
open Reversible

variable {n k m N : ℕ}

/-- One bounded-fan-in instruction referring to any earlier values. -/
inductive Op (m : ℕ) where
  | xor (i j : Fin m)
  | and (i j : Fin m)
  | neg (i : Fin m)
  deriving DecidableEq, Repr

def Op.read (a : Op m) (v : Bits m) : Bool :=
  match a with
  | .xor i j => v i ^^ v j
  | .and i j => v i && v j
  | .neg i => !(v i)

/-- The single-result instructions have exact prices in Clifford+T gates. -/
def Op.cost : Op m → ℕ
  | .xor .. | .neg .. => 2
  | .and i j => if i = j then 1 else 15

theorem Op.cost_le (a : Op m) : a.cost ≤ 15 := by
  cases a <;> simp [cost]
  split <;> decide

private theorem before (h : m < N) (i : Fin m) :
    i.castLE h.le ≠ (⟨m,h⟩ : Fin N) := by
  intro e
  exact i.isLt.ne (congrArg Fin.val e)

def Op.write (h : m < N) : Op m → List (Reversible N)
  | .xor i j => [.cx (i.castLE h.le) ⟨m,h⟩ (before h i),
                 .cx (j.castLE h.le) ⟨m,h⟩ (before h j)]
  | .neg i => [.x ⟨m,h⟩, .cx (i.castLE h.le) ⟨m,h⟩ (before h i)]
  | .and i j =>
    if e : i = j then [.cx (i.castLE h.le) ⟨m,h⟩ (before h i)] else
      [.ccx (i.castLE h.le) (j.castLE h.le) ⟨m,h⟩
        (fun he => e (Fin.castLE_inj.mp he)) (before h i) (before h j)]

theorem Op.write_bill (a : Op m) (h : m < N) : bill (a.write h) = a.cost := by
  cases a with
  | and i j => by_cases e : i = j <;> simp [write,cost,bill,price,e]
  | _ => rfl

theorem Op.write_size (a : Op m) (h : m < N) : (a.write h).length ≤ 2 := by
  cases a with
  | and i j => by_cases e : i = j <;> simp [write,e]
  | _ => exact le_rfl

theorem Op.write_other (a : Op m) (h : m < N) (w : Bits N) (i : Fin N)
    (hi : i.val ≠ m) : execute (a.write h) w i = w i := by
  have ne : i ≠ (⟨m,h⟩ : Fin N) := fun eq => hi (congrArg Fin.val eq)
  cases a with
  | xor => simp only [write,execute_cons,execute_nil,cx_other _ ne]
  | neg =>
    simp only [write,execute_cons,execute_nil,cx_other _ ne]
    exact flip_other ne _
  | and j l =>
    rw [write]
    split
    · simp only [execute_cons,execute_nil,cx_other _ ne]
    · simp [update,doubleFlip,ite_apply,ne]

theorem Op.write_target (a : Op m) (h : m < N) (w : Bits N) :
    execute (a.write h) w ⟨m,h⟩ =
      (w ⟨m,h⟩ ^^ a.read (fun i => w (i.castLE h.le))) := by
  cases a with
  | xor i j =>
    simp only [write,execute_cons,execute_nil,cx_target,cx_other _ (before h j),read,
      Bool.xor_assoc]
  | neg i =>
    simp only [write,execute_cons,execute_nil,cx_target,read]
    simp only [update,flip_self,flip_other (before h i)]
    cases w ⟨m,h⟩ <;> cases w (i.castLE h.le) <;> rfl
  | and i j =>
    rw [write]
    split
    · subst j
      simp only [execute_cons,execute_nil,cx_target,read,Bool.and_self]
    · cases hi : w (i.castLE h.le) <;> cases hj : w (j.castLE h.le) <;>
        simp [update,doubleFlip,hi,hj,read]

/-- A program with n inputs and k instructions. The final value vector
contains all inputs and intermediate values, so fan-out is unrestricted. -/
inductive Program (n : ℕ) : ℕ → Type where
  | nil : Program n 0
  | snoc {k : ℕ} (p : Program n k) (a : Op (n+k)) : Program n (k+1)

namespace Program

def values : {k : ℕ} → Program n k → Bits n → Bits (n+k)
  | _, .nil, v => v
  | _, .snoc p a, v => Fin.snoc (α := fun _ => Bool) (p.values v) (a.read (p.values v))

@[simp] theorem values_old (p : Program n k) (a : Op (n+k)) (x : Bits n) (i : Fin (n+k)) :
    (p.snoc a).values x i.castSucc = p.values x i := by
  rw [values,Fin.snoc_castSucc]

@[simp] theorem values_new (p : Program n k) (a : Op (n+k)) (x : Bits n) :
    (p.snoc a).values x (Fin.last (n+k)) = a.read (p.values x) := by
  rw [values]
  exact Fin.snoc_last (α := fun _ => Bool) _ _

def compute : {k : ℕ} → Program n k → n+k ≤ N → List (Reversible N)
  | _, .nil, _ => []
  | _, .snoc p a, h => p.compute (Nat.le_of_succ_le h) ++ a.write h

def cost : {k : ℕ} → Program n k → ℕ
  | _, .nil => 0
  | _, .snoc p a => p.cost + a.cost

theorem cost_le (p : Program n k) : p.cost ≤ 15 * k := by
  induction p with
  | nil => exact le_rfl
  | snoc p a ih => rw [cost,Nat.mul_succ]; exact Nat.add_le_add ih a.cost_le

theorem compute_bill (p : Program n k) (h : n+k ≤ N) : bill (p.compute h) = p.cost := by
  induction p with
  | nil => rfl
  | snoc p a ih => rw [compute,bill_append,ih,a.write_bill,cost]

theorem compute_size (p : Program n k) (h : n+k ≤ N) : (p.compute h).length ≤ 2*k := by
  induction p with
  | nil => exact le_rfl
  | snoc p a ih =>
    rw [compute,List.length_append,Nat.mul_succ]
    exact Nat.add_le_add (ih _) (a.write_size _)

/-- The open tape has the specified prefix, and everything above it is
unchanged. Only the k freshly allocated bits require zero initialization. -/
theorem compute_correct (p : Program n k) (h : n+k ≤ N) (x : Bits n) (w : Bits N)
    (input : ∀ i : Fin n, w (i.castLE (by omega)) = x i)
    (clean : ∀ i : Fin N, n ≤ i.val → i.val < n+k → w i = false) :
    (∀ i : Fin (n+k), execute (p.compute h) w (i.castLE h) = p.values x i) ∧
    (∀ i : Fin N, n+k ≤ i.val → execute (p.compute h) w i = w i) := by
  induction p with
  | nil => exact ⟨input,fun _ _ => rfl⟩
  | @snoc k p a ih =>
    have hk : n+k < N := h
    obtain ⟨prefixEq,rest⟩ := ih hk.le input (fun i lo hi => clean i lo (by omega))
    rw [compute,execute_append]
    constructor
    · intro i
      cases i using Fin.lastCases (n := n+k) with
      | cast i =>
        rw [a.write_other _ _ (i.castSucc.castLE h) i.isLt.ne,values_old]
        exact prefixEq i
      | last =>
        rw [values_new]
        change execute (a.write hk) (execute (p.compute hk.le) w) ⟨n+k,hk⟩ = _
        rw [a.write_target,rest _ le_rfl,clean _ (by simp) (by simp),Bool.false_xor]
        exact congrArg a.read (funext prefixEq)
    · intro i hi
      rw [a.write_other _ _ _ (show i.val ≠ n+k by omega),rest i (by omega)]

end Program
end Fourier.CliffordT.Boolean
