import Fourier.CliffordPlacement

/-!
# The 15-gate Toffoli word

This is the chronological CCX word in `experiments/finite_gate_lowering.py`.
The identity holds on arbitrary complex superpositions and any three
distinct wires, with no global phase and no extra wire.
-/

namespace Fourier.CliffordT

variable {n : ℕ}

theorem Gate.cx_apply (c i : Fin n) (ne : c ≠ i) (x : State n) (b : Bits n) :
    (Gate.cx c i ne).unitary x b = x (controlledFlip c i b) := by
  simp [Gate.apply,raw,diag,off,jump]

theorem Gate.x_apply (i : Fin n) (x : State n) (b : Bits n) :
    (Gate.x i).unitary x b = x (flip i b) := by
  simp [Gate.apply,raw,diag,off,jump]

theorem Gate.phase_apply (i : Fin n) (p : Phase) (x : State n) (b : Bits n) :
    (Gate.phase i p).unitary x b = (if b i then p.value else 1) * x b := by
  simp [Gate.apply,raw,diag,off]

theorem Gate.h_apply (i : Fin n) (x : State n) (b : Bits n) :
    (Gate.h i).unitary x b =
      (if b i then -halfRoot else halfRoot) * x b + halfRoot * x (flip i b) := by
  rfl

variable (a b t : Fin n) (ab : a ≠ b) (at' : a ≠ t) (bt : b ≠ t)

private def middle : Circuit n :=
  [.cx b t bt, .phase t .tdg, .cx a t at', .phase t .t, .cx b t bt,
   .phase t .tdg, .cx a t at', .phase b .t, .phase t .t]

private def tailWord : Circuit n :=
  [.cx a b ab, .phase a .t, .phase b .tdg, .cx a b ab]

def toffoli : Circuit n :=
  [.h t] ++ middle a b t at' bt ++ [.h t] ++ tailWord a b ab

@[simp] theorem toffoli_length : (toffoli a b t ab at' bt).length = 15 := rfl

def doubleFlip (w : Bits n) : Bits n := if w a && w b then flip t w else w

private theorem phaseIdentity (x : State n) (w : Bits n) :
    eval (middle a b t at' bt ++ tailWord a b ab) x w =
      if w a && w b && w t then -(x w) else x w := by
  have unit : Phase.tdg.value * Phase.t.value = 1 := by
    rw [show Phase.tdg = Phase.t.dagger from rfl,Phase.value_dagger, Phase.value_unit]
  have fourth : Phase.t.value ^ 4 = -1 := by
    rw [show 4 = 2*2 by decide,pow_mul,Phase.t_sq,Complex.I_sq]
  simp only [eval_append, middle,tailWord,eval_cons,eval_nil,Gate.cx_apply,Gate.phase_apply]
  cases ha : w a <;> cases hb : w b <;> cases ht : w t <;>
    simp [controlledFlip,ha,hb,ht,ab,at',bt]
  all_goals
    first
    | exact calc
        _ = (Phase.tdg.value * Phase.t.value) ^ 2 * x w := by ring
        _ = x w := by rw [unit,one_pow,one_mul]
    | exact calc
        _ = Phase.t.value ^ 4 * x w := by ring
        _ = -x w := by rw [fourth,neg_one_mul]

include at' bt in
private theorem tail_commutes (x : State n) :
    eval (tailWord a b ab) ((Gate.h t).unitary x) =
      (Gate.h t).unitary (eval (tailWord a b ab) x) := by
  ext w
  simp only [tailWord,eval_cons,eval_nil,Gate.cx_apply,Gate.phase_apply,Gate.h_apply]
  cases ha : w a <;> cases hb : w b <;> cases ht : w t <;>
    simp [controlledFlip,ha,hb,ht,ab,at',bt] <;> ring

/-- The literal word implements doubly controlled X on all amplitudes. -/
theorem eval_toffoli (x : State n) (w : Bits n) :
    eval (toffoli a b t ab at' bt) x w = x (doubleFlip a b t w) := by
  rw [toffoli,eval_append,eval_append,eval_append,eval_cons,eval_nil,eval_cons,eval_nil,
    tail_commutes a b t ab at' bt,← eval_append,Gate.h_apply,
    phaseIdentity,phaseIdentity,Gate.h_apply,Gate.h_apply,flip_flip]
  have half : halfRoot ^ 2 = 1 / 2 := halfRoot_sq
  cases ha : w a <;> cases hb : w b <;> cases ht : w t <;>
    simp [doubleFlip,at',bt,ha,hb,ht] <;> ring_nf <;> rw [half] <;> ring

include at' bt in
theorem doubleFlip_inv (w : Bits n) : doubleFlip a b t (doubleFlip a b t w) = w := by
  cases ha : w a <;> cases hb : w b <;> simp [doubleFlip,ha,hb,at',bt]

/-- Reversible arithmetic can emit these instructions before lowering. -/
inductive Reversible (n : ℕ) where
  | x (i : Fin n)
  | cx (c i : Fin n) (ne : c ≠ i)
  | ccx (a b t : Fin n) (ab : a ≠ b) (at' : a ≠ t) (bt : b ≠ t)
  deriving DecidableEq, Repr

namespace Reversible

def update : Reversible n → Bits n → Bits n
  | .x i => flip i
  | .cx c i _ => controlledFlip c i
  | .ccx a b t _ _ _ => doubleFlip a b t

def word : Reversible n → Circuit n
  | .x i => [.x i]
  | .cx c i ne => [.cx c i ne]
  | .ccx a b t ab at' bt => toffoli a b t ab at' bt

def price : Reversible n → ℕ
  | .ccx .. => 15
  | _ => 1

@[simp] theorem word_length (g : Reversible n) : g.word.length = g.price := by
  cases g <;> rfl

@[simp] theorem update_update (g : Reversible n) (w : Bits n) :
    g.update (g.update w) = w := by
  cases g with
  | x => exact flip_flip _ _
  | cx c i ne => exact controlledFlip_inv ne _
  | ccx a b t _ at' bt => exact doubleFlip_inv a b t at' bt _

theorem eval_word (g : Reversible n) (x : State n) (w : Bits n) :
    eval g.word x w = x (g.update w) := by
  cases g with
  | x => exact Gate.x_apply _ _ _
  | cx c i ne => exact Gate.cx_apply c i ne _ _
  | ccx a b t ab at' bt => exact eval_toffoli a b t ab at' bt _ _

/-- The Boolean simulation and lowering routines operate on the same list. -/
def execute (gs : List (Reversible n)) (w : Bits n) : Bits n :=
  gs.foldl (fun a g => g.update a) w

def lower (gs : List (Reversible n)) : Circuit n := gs.flatMap word

theorem lower_length (gs : List (Reversible n)) :
    (lower gs).length = (gs.map price).sum := by
  induction gs with
  | nil => rfl
  | cons g gs ih =>
    change (g.word ++ lower gs).length = g.price + (gs.map price).sum
    rw [List.length_append,word_length,ih]

/-- Every output amplitude is preserved at the classically computed
image, including its complex phase. The register size is unchanged. -/
theorem eval_lower (gs : List (Reversible n)) (x : State n) (w : Bits n) :
    eval (lower gs) x (execute gs w) = x w := by
  induction gs generalizing x w with
  | nil => rfl
  | cons g gs ih =>
    change eval (g.word ++ lower gs) x (execute gs (g.update w)) = _
    rw [eval_append,ih,eval_word,update_update]

theorem eval_lower_reverse (gs : List (Reversible n)) (x : State n) (w : Bits n) :
    eval (reverse (lower gs)) x w = x (execute gs w) := by
  have h := eval_lower gs ((eval (lower gs)).symm x) w
  rw [LinearIsometryEquiv.apply_symm_apply] at h
  rw [eval_reverse]
  exact h.symm

end Reversible
end Fourier.CliffordT
