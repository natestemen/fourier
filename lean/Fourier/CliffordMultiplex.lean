import Fourier.CliffordRotation

/-!
# A coherent target qubit with an arbitrary control register

The last wire is the target. Each fixed value of all preceding wires
selects one two-dimensional block. The operator error over the entire
Hilbert space is at most the maximum error over these blocks. These
identities apply to arbitrary states including entangled spectators.
-/

namespace Fourier.CliffordT.Rotation

variable {m : ℕ}

/-- Append a one-wire basis value to the control register. -/
def join (w : Bits m) (b : Bits 1) : Bits (m+1) :=
  Fin.snoc (α := fun _ => Bool) w (b 0)

@[simp] theorem join_old (w : Bits m) (b : Bits 1) (i : Fin m) :
    join w b i.castSucc = w i := Fin.snoc_castSucc (α := fun _ => Bool) _ _ _

@[simp] theorem join_last (w : Bits m) (b : Bits 1) :
    join w b (Fin.last m) = b 0 := Fin.snoc_last (α := fun _ => Bool) _ _

def split : Bits (m+1) ≃ Bits m × Bits 1 where
  toFun b := (fun i => b i.castSucc,fun _ => b (Fin.last m))
  invFun a := join a.1 a.2
  left_inv b := Fin.snoc_init_self (α := fun _ => Bool) b
  right_inv := by
    rintro ⟨w,b⟩
    exact Prod.ext (funext (join_old w b)) (funext fun i =>
      (join_last w b).trans (congrArg b (Subsingleton.elim 0 i)))

@[simp] theorem split_join (w : Bits m) (b : Bits 1) : split (join w b) = (w,b) :=
  split.apply_symm_apply (w,b)

theorem join_flip (w : Bits m) (b : Bits 1) :
    flip (Fin.last m) (join w b) = join w (flip 0 b) := by
  funext i
  cases i using Fin.lastCases with
  | last => simp
  | cast i => simp

def target (m : ℕ) : Fin 1 ↪ Fin (m+1) :=
  ⟨fun _ => Fin.last m,fun _ _ _ => Subsingleton.elim _ _⟩

/-- The active and inactive branches both contain a word and its literal
inverse. The control wire cannot be the target. -/
def controlled (i : Fin m) (V : Circuit 1) : Circuit (m+1) :=
  let C := Gate.cx i.castSucc (Fin.last m) (Fin.castSucc_lt_last _).ne
  place (target m) V ++ [C] ++ reverse (place (target m) V) ++ [C]

theorem controlled_length (i : Fin m) (V : Circuit 1) :
    (controlled i V).length = 2 * V.length + 2 := by
  simp [controlled]
  omega

noncomputable section

def pair (w : Bits m) (ψ : State (m+1)) : Qubit :=
  WithLp.toLp 2 fun b => ψ (join w b)

@[simp] theorem pair_apply (w : Bits m) (ψ : State (m+1)) (b : Bits 1) :
    pair w ψ b = ψ (join w b) := rfl

@[simp] theorem pair_zero (w : Bits m) : pair w 0 = 0 := rfl

theorem pair_ext {ψ χ : State (m+1)} (h : ∀ w, pair w ψ = pair w χ) : ψ = χ := by
  ext b
  obtain ⟨⟨w,t⟩,rfl⟩ := split.symm.surjective b
  exact congrFun (show (pair w ψ).ofLp = (pair w χ).ofLp by rw [h]) t

theorem norm_pairs (ψ : State (m+1)) : ‖ψ‖^2 = ∑ w, ‖pair w ψ‖^2 := by
  rw [PiLp.norm_sq_eq_of_L2,← Equiv.sum_comp split.symm (fun b => ‖ψ b‖^2),
    Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun w _ => ?_
  rw [PiLp.norm_sq_eq_of_L2]
  rfl

private theorem fill_target (w : Bits m) (b : Bits 1) :
    fill (target m) (join w (fun _ => false)) b = join w b := by
  funext j
  cases j using Fin.lastCases with
  | last =>
    rw [join_last]
    exact fill_apply _ _ _ 0
  | cast j =>
    rw [fill_outside,join_old,join_old]
    rintro ⟨i,e⟩
    exact (Fin.castSucc_lt_last j).ne e.symm

theorem pair_place (w : Bits m) (V : Circuit 1) (ψ : State (m+1)) :
    pair w (eval (place (target m) V) ψ) = eval V (pair w ψ) := by
  have aux (x : State (m+1)) :
      slice (target m) (join w (fun _ => false)) x = pair w x := by
    ext b
    change x (fill _ _ _) = _
    rw [fill_target]
    rfl
  rw [← aux, slice_eval,aux]

private theorem pair_cx (i : Fin m) (w : Bits m) (ψ : State (m+1)) :
    pair w ((Gate.cx i.castSucc (Fin.last m) (Fin.castSucc_lt_last i).ne).unitary ψ) =
      (if w i then X else LinearIsometryEquiv.refl ℂ Qubit) (pair w ψ) := by
  ext b
  cases h : w i <;> simp [Gate.cx_apply,controlledFlip,h,join_flip]

/-- Exact action of the phase-safe public template on each control sector. -/
theorem pair_controlled (i : Fin m) (V : Circuit 1) (w : Bits m) (ψ : State (m+1)) :
    pair w (eval (controlled i V) ψ) = branch V (w i) (pair w ψ) := by
  rw [controlled,eval_append,eval_append,eval_append,eval_cons,eval_nil,
    eval_cons,eval_nil,pair_cx,← place_reverse,pair_place,pair_cx,pair_place,eval_reverse]
  rfl

/-- Blockwise application, with the other m bits unchanged. -/
def applyBlocks (U : Bits m → Unitary 1) (ψ : State (m+1)) : State (m+1) :=
  WithLp.toLp 2 fun b => U (split b).1 (pair (split b).1 ψ) (split b).2

@[simp] theorem pair_blocks (U : Bits m → Unitary 1) (ψ : State (m+1)) (w : Bits m) :
    pair w (applyBlocks U ψ) = U w (pair w ψ) := by
  ext b
  change U (split (join w b)).1 (pair (split (join w b)).1 ψ) (split (join w b)).2 = _
  rw [split_join]

def direct (U : Bits m → Unitary 1) : Unitary (m+1) where
  toFun := applyBlocks U
  invFun := applyBlocks (fun w => (U w).symm)
  left_inv ψ := by apply pair_ext; intro w; simp
  right_inv ψ := by apply pair_ext; intro w; simp
  map_add' ψ χ := by
    apply pair_ext
    intro w
    have h (a b : State (m+1)) : pair w (a+b) = pair w a + pair w b := rfl
    rw [h,pair_blocks,pair_blocks,pair_blocks,h,map_add]
  map_smul' z ψ := by
    apply pair_ext
    intro w
    have h (a : State (m+1)) : pair w (z • a) = z • pair w a := rfl
    rw [RingHom.id_apply,h,pair_blocks,pair_blocks,h,map_smul]
  norm_map' ψ := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    change ‖applyBlocks U ψ‖^2 = ‖ψ‖^2
    rw [norm_pairs,norm_pairs ψ]
    simp only [pair_blocks,LinearIsometryEquiv.norm_map]

@[simp] theorem pair_direct (U : Bits m → Unitary 1) (ψ : State (m+1)) (w : Bits m) :
    pair w (direct U ψ) = U w (pair w ψ) := pair_blocks _ _ _

/-- Uniform errors on the two-dimensional fibers combine by a maximum,
not by summing over control labels. -/
theorem block_error (A B : Unitary (m+1)) {δ : ℝ} (hδ : 0 ≤ δ)
    (h : ∀ w ψ, dist (pair w (A ψ)) (pair w (B ψ)) ≤ δ * ‖pair w ψ‖) :
    ‖op A - op B‖ ≤ δ := by
  apply ContinuousLinearMap.opNorm_le_bound _ hδ
  intro ψ
  change ‖A ψ - B ψ‖ ≤ δ * ‖ψ‖
  apply le_of_sq_le_sq _ (mul_nonneg hδ (norm_nonneg _))
  rw [norm_pairs,mul_pow,norm_pairs ψ,Finset.mul_sum]
  refine Finset.sum_le_sum fun w _ => ?_
  rw [← mul_pow]
  have hh := pow_le_pow_left₀ dist_nonneg (h w ψ) 2
  rw [dist_eq_norm_sub] at hh
  exact hh

end
end Fourier.CliffordT.Rotation
