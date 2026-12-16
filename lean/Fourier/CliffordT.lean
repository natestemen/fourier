import Mathlib.Analysis.InnerProductSpace.PiL2
import Mathlib.Tactic.Ring

/-!
# Indexed Clifford+T circuits

The finite instruction set is X, H, CNOT, Z, S, S†, T and T†. Addresses,
supports, inverse words, and changes of wire indices are executable. A CNOT
cannot alias its control and target. On complex amplitudes a gate is a
diagonal term plus a scalar times a basis involution. This gives explicit
columns and an adjoint calculation on the entire Hilbert space.
-/

namespace Fourier.CliffordT

abbrev Bits (n : ℕ) := Fin n → Bool
abbrev State (n : ℕ) := EuclideanSpace ℂ (Bits n)

inductive Phase where
  | z | s | sdg | t | tdg
  deriving DecidableEq, Repr

inductive Gate (n : ℕ) where
  | x (i : Fin n)
  | h (i : Fin n)
  | cx (c i : Fin n) (ne : c ≠ i)
  | phase (i : Fin n) (p : Phase)
  deriving DecidableEq, Repr

abbrev Circuit (n : ℕ) := List (Gate n)

variable {n m : ℕ}

def Phase.dagger : Phase → Phase
  | .z => .z
  | .s => .sdg
  | .sdg => .s
  | .t => .tdg
  | .tdg => .t

@[simp] theorem Phase.dagger_dagger (p : Phase) : p.dagger.dagger = p := by cases p <;> rfl

/-- Flip exactly one physical wire. -/
def flip (i : Fin n) (b : Bits n) : Bits n := fun j => if j = i then !(b j) else b j

@[simp] theorem flip_self (i : Fin n) (b : Bits n) : flip i b i = !(b i) := by simp [flip]

@[simp] theorem flip_other {i j : Fin n} (ne : j ≠ i) (b : Bits n) :
    flip i b j = b j := if_neg ne

@[simp] theorem flip_flip (i : Fin n) (b : Bits n) : flip i (flip i b) = b := by
  funext j
  by_cases eq : j = i <;> simp [flip,eq]

def controlledFlip (c i : Fin n) (b : Bits n) : Bits n :=
  if b c then flip i b else b

theorem controlledFlip_inv {c i : Fin n} (ne : c ≠ i) (b : Bits n) :
    controlledFlip c i (controlledFlip c i b) = b := by
  cases h : b c <;> simp [controlledFlip,h,ne]

namespace Gate

def dagger : Gate n → Gate n
  | .phase i p => .phase i p.dagger
  | g => g

@[simp] theorem dagger_dagger (g : Gate n) : g.dagger.dagger = g := by
  cases g <;> simp [dagger]

def wires : Gate n → List (Fin n)
  | .h i | .x i | .phase i _ => [i]
  | .cx c i _ => [c,i]

@[simp] theorem wires_dagger (g : Gate n) : g.dagger.wires = g.wires := by
  cases g <;> rfl

theorem wires_nodup (g : Gate n) : g.wires.Nodup := by
  cases g with
  | cx c i ne => simp [wires,ne]
  | _ => simp [wires]

def place (f : Fin n ↪ Fin m) : Gate n → Gate m
  | .x i => .x (f i)
  | .h i => .h (f i)
  | .phase i p => .phase (f i) p
  | .cx c i ne => .cx (f c) (f i) (f.injective.ne ne)

@[simp] theorem wires_place (f : Fin n ↪ Fin m) (g : Gate n) :
    (g.place f).wires = g.wires.map f := by cases g <;> rfl

@[simp] theorem dagger_place (f : Fin n ↪ Fin m) (g : Gate n) :
    (g.place f).dagger = g.dagger.place f := by cases g <;> rfl

def jump : Gate n → Bits n → Bits n
  | .cx c i _ => controlledFlip c i
  | .x i | .h i => flip i
  | .phase _ _ => id

@[simp] theorem jump_dagger (g : Gate n) : g.dagger.jump = g.jump := by cases g <;> rfl

@[simp] theorem jump_jump (g : Gate n) (b : Bits n) : g.jump (g.jump b) = b := by
  cases g with
  | cx c i ne => exact controlledFlip_inv ne b
  | _ => simp [jump]

theorem jump_outside (g : Gate n) (b : Bits n) (j : Fin n) (hj : j ∉ g.wires) :
    g.jump b j = b j := by
  cases g <;> simp only [wires,List.mem_cons,List.not_mem_nil,or_false,not_or] at hj
  · exact flip_other hj _
  · exact flip_other hj _
  · simp [jump,controlledFlip,ite_apply,hj.2]
  · rfl

end Gate

/-- Inverse instructions run in the opposite chronological order. -/
def reverse (gs : Circuit n) : Circuit n := gs.reverse.map Gate.dagger

@[simp] theorem reverse_length (gs : Circuit n) : (reverse gs).length = gs.length := by
  simp [reverse]

@[simp] theorem reverse_append (gs hs : Circuit n) :
    reverse (gs ++ hs) = reverse hs ++ reverse gs := by simp [reverse]

@[simp] theorem reverse_cons (g : Gate n) (gs : Circuit n) :
    reverse (g :: gs) = reverse gs ++ [g.dagger] := by simp [reverse]

@[simp] theorem reverse_reverse (gs : Circuit n) : reverse (reverse gs) = gs := by
  induction gs with
  | nil => rfl
  | cons g gs ih => rw [reverse_cons,reverse_append,ih]; simp [reverse]

noncomputable section
open scoped ComplexConjugate

/-- The real amplitude 1/√2, written as √2/2. -/
def halfRoot : ℂ := (Real.sqrt 2 : ℂ) / 2

@[simp] theorem conj_halfRoot : conj halfRoot = halfRoot := by
  rw [halfRoot,← (one_add_one_eq_two : (1:ℂ)+1 = 2),map_div₀,map_add,map_one,Complex.conj_ofReal]

theorem halfRoot_sq : halfRoot ^ 2 = 1 / 2 := by
  rw [halfRoot,div_pow,← Complex.ofReal_pow,Real.sq_sqrt (by norm_num)]
  norm_num

def Phase.value : Phase → ℂ
  | .z => -1
  | .s => Complex.I
  | .sdg => -Complex.I
  | .t => (1 + Complex.I) * halfRoot
  | .tdg => (1 - Complex.I) * halfRoot

@[simp] theorem Phase.value_dagger (p : Phase) : p.dagger.value = conj p.value := by
  cases p <;> simp [dagger,value,sub_eq_add_neg]

theorem Phase.t_sq : Phase.t.value ^ 2 = Complex.I := by
  rw [value,mul_pow,halfRoot_sq,add_sq,Complex.I_sq]
  ring

@[simp] theorem Phase.value_unit (p : Phase) : conj p.value * p.value = 1 := by
  have h : (1 - Complex.I) * halfRoot * ((1 + Complex.I) * halfRoot) = 1 := by
    calc
      _ = (1 - Complex.I ^ 2) * halfRoot ^ 2 := by ring
      _ = 1 := by rw [halfRoot_sq, Complex.I_sq]; norm_num
  cases p with
  | t => rw [← value_dagger]; exact h
  | tdg => rw [← value_dagger,mul_comm]; exact h
  | _ => simp [value]

namespace Gate

def diag : Gate n → Bits n → ℂ
  | .phase i p, b => if b i then p.value else 1
  | .h i, b => if b i then -halfRoot else halfRoot
  | _, _ => 0

def off : Gate n → ℂ
  | .phase _ _ => 0
  | .h _ => halfRoot
  | _ => 1

@[simp] theorem diag_dagger (g : Gate n) (b : Bits n) :
    g.dagger.diag b = conj (g.diag b) := by
  cases g <;> simp only [dagger,diag] <;> first | (split <;> simp) | simp

@[simp] theorem off_dagger (g : Gate n) : g.dagger.off = g.off := by cases g <;> rfl

@[simp] theorem conj_off (g : Gate n) : conj g.off = g.off := by cases g <;> simp [off]

theorem norm_identity (g : Gate n) (b : Bits n) :
    conj (g.diag b) * g.diag b + g.off ^ 2 = 1 := by
  cases g with
  | h i =>
    have h : halfRoot * halfRoot + halfRoot ^ 2 = 1 := by
      rw [← sq,halfRoot_sq]
      norm_num
    cases hb : b i <;> simpa [diag,off,hb] using h
  | phase i p => cases hb : b i <;> simp [diag,off,hb]
  | _ => simp [diag,off]

theorem cross_identity (g : Gate n) (b : Bits n) :
    (conj (g.diag b) + g.diag (g.jump b)) * g.off = 0 := by
  cases g with
  | h i => cases hb : b i <;> simp [diag,off,jump,hb]
  | _ => simp [diag,off]

/-- One row has at most two contributions, even on a superposition. -/
def raw (g : Gate n) (x : Bits n → ℂ) (b : Bits n) : ℂ :=
  g.diag b * x b + g.off * x (g.jump b)

theorem raw_inverse (g : Gate n) (x : Bits n → ℂ) : g.dagger.raw (g.raw x) = x := by
  funext b
  simp only [raw,diag_dagger,jump_dagger,off_dagger,jump_jump]
  calc
    _ = (conj (g.diag b) * g.diag b + g.off ^ 2) * x b +
        (conj (g.diag b) + g.diag (g.jump b)) * g.off * x (g.jump b) := by ring
    _ = x b := by rw [norm_identity,cross_identity,one_mul,zero_mul,add_zero]

theorem raw_adjoint (g : Gate n) (x y : Bits n → ℂ) :
    (∑ b, y b * conj (g.raw x b)) = ∑ b, g.dagger.raw y b * conj (x b) := by
  have h : (∑ b, y b * (g.off * conj (x (g.jump b)))) =
      ∑ b, g.off * y (g.jump b) * conj (x b) := by
    let e := Function.Involutive.toPerm g.jump g.jump_jump
    rw [← Equiv.sum_comp e (fun b => g.off * y (g.jump b) * conj (x b))]
    change _ = ∑ b, g.off * y (g.jump (g.jump b)) * conj (x (g.jump b))
    simp_rw [jump_jump]
    exact Finset.sum_congr rfl fun _ _ => by ring
  simp only [raw,diag_dagger,jump_dagger,off_dagger,map_add,map_mul,conj_off,
    mul_add,add_mul,Finset.sum_add_distrib]
  rw [h]
  congr 1
  exact Finset.sum_congr rfl fun _ _ => by ring

def linear (g : Gate n) : State n ≃ₗ[ℂ] State n where
  toFun x := WithLp.toLp 2 (g.raw x)
  invFun y := WithLp.toLp 2 (g.dagger.raw y)
  left_inv x := by
    ext b
    exact congrFun (g.raw_inverse x) b
  right_inv x := by
    have h := g.dagger.raw_inverse x
    rw [dagger_dagger] at h
    ext b
    exact congrFun h b
  map_add' x y := by
    ext b
    change g.raw (fun a => x a + y a) b = g.raw x b + g.raw y b
    unfold raw
    ring
  map_smul' c x := by
    ext b
    change g.raw (fun a => c * x a) b = c * g.raw x b
    unfold raw
    ring

theorem linear_inner (g : Gate n) (x y : State n) :
    inner ℂ (g.linear x) (g.linear y) = inner ℂ x y := by
  have h := g.raw_adjoint x (g.raw y)
  rw [raw_inverse] at h
  simp only [PiLp.inner_apply,RCLike.inner_apply]
  exact h

/-- Complex linear and isometric, with inverse exactly the dagger instruction. -/
def unitary (g : Gate n) : State n ≃ₗᵢ[ℂ] State n :=
  g.linear.isometryOfInner g.linear_inner

theorem apply (g : Gate n) (x : State n) (b : Bits n) : g.unitary x b = g.raw x b := rfl

@[simp] theorem unitary_dagger (g : Gate n) : g.dagger.unitary = g.unitary.symm := by
  ext x b
  rfl

theorem column (g : Gate n) (a b : Bits n) :
    g.unitary (EuclideanSpace.basisFun (Bits n) ℂ a) b =
      (if b = a then g.diag b else 0) + (if g.jump b = a then g.off else 0) := by
  simp [apply,raw,EuclideanSpace.basisFun_apply,PiLp.single_apply,mul_ite]

end Gate

/-- The list is in chronological order. -/
def eval : Circuit n → State n ≃ₗᵢ[ℂ] State n
  | [] => LinearIsometryEquiv.refl ℂ _
  | g :: gs => g.unitary.trans (eval gs)

@[simp] theorem eval_nil (x : State n) : eval [] x = x := rfl

theorem eval_cons (g : Gate n) (gs : Circuit n) (x : State n) :
    eval (g :: gs) x = eval gs (g.unitary x) := rfl

theorem eval_append (gs hs : Circuit n) (x : State n) :
    eval (gs ++ hs) x = eval hs (eval gs x) := by
  induction gs generalizing x with
  | nil => rfl
  | cons g gs ih => exact ih _

@[simp] theorem eval_reverse (gs : Circuit n) : eval (reverse gs) = (eval gs).symm := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    ext x
    rw [reverse_cons,eval_append,ih,eval_cons,eval_nil,Gate.unitary_dagger]
    rfl

end
end Fourier.CliffordT
