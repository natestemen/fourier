import Fourier.ProbabilityRotation

/-!
# Placing computed rotations on chosen data bits

Relabelling a gate leaves its price unchanged. We swap the chosen target
wire with the final wire by reindexing the word at compile time. The
Boolean scratch interval is fixed pointwise. The extra wire may have
an arbitrary basis value and is a spectator when the angle is independent
of that value.
-/

namespace Fourier.CliffordT.Digit
open Rotation Equiv

variable {N n k : ℕ}

def wiring (k : ℕ) (i : Fin n) : Perm (Fin (n+k+1)) :=
  swap (i.castAdd k).castSucc (Fin.last (n+k))

def packets (f : Perm (Fin N)) : Perm (Bits N) where
  toFun x := x ∘ f
  invFun x := x ∘ f.symm
  left_inv x := by funext i; simp
  right_inv x := by funext i; simp

noncomputable section

private def reindexLinear (f : Perm (Fin N)) : State N ≃ₗ[ℂ] State N where
  toFun ψ := WithLp.toLp 2 fun x => ψ (packets f x)
  invFun ψ := WithLp.toLp 2 fun x => ψ ((packets f).symm x)
  left_inv ψ := by ext x; simp
  right_inv ψ := by ext x; simp
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def reindex (f : Perm (Fin N)) : Unitary N :=
  (reindexLinear f).isometryOfInner fun x y => by
    rw [PiLp.inner_apply,PiLp.inner_apply]
    exact Equiv.sum_comp (packets f) (fun b => inner ℂ (x b) (y b))

theorem reindex_apply (f : Perm (Fin N)) (ψ : State N) (x : Bits N) :
    reindex f ψ x = ψ (x ∘ f) := rfl

theorem permuted (f : Perm (Fin N)) (gs : Circuit N) (ψ : State N) :
    reindex f.symm (eval (place f.toEmbedding gs) ψ) = eval gs (reindex f.symm ψ) := by
  let b : Bits N := fun _ => false
  have e (v : State N) : slice f.toEmbedding b v = reindex f.symm v := by
    ext x
    change v (fill f.toEmbedding b x) = v (x ∘ f.symm)
    apply congrArg v.ofLp
    funext j
    obtain ⟨i,rfl⟩ := f.surjective j
    exact (fill_apply f.toEmbedding b x i).trans (by simp)
  have h := slice_eval f.toEmbedding gs b ψ
  rw [e,e] at h
  exact h

def exchanged (k : ℕ) (i : Fin n) (U : Unitary (n+k+1)) : Unitary (n+k+1) :=
  ((reindex (wiring k i)).trans U).trans (reindex (wiring k i))

theorem exchange_twice (k : ℕ) (i : Fin n) (ψ : State (n+k+1)) :
    reindex (wiring k i) (reindex (wiring k i) ψ) = ψ := by
  ext x
  rw [reindex_apply,reindex_apply]
  apply congrArg ψ.ofLp
  funext j
  exact congrArg x (swap_apply_self _ _ _)

theorem exchange_eval (k : ℕ) (i : Fin n) (gs : Circuit (n+k+1)) (ψ : State (n+k+1)) :
    eval (place (wiring k i).toEmbedding gs) ψ = exchanged k i (eval gs) ψ := by
  have h := permuted (wiring k i) gs ψ
  rw [show (wiring k i).symm = wiring k i from rfl] at h
  exact (exchange_twice _ _ _).symm.trans (congrArg (reindex (wiring k i)) h)

theorem exchange_error (k : ℕ) (i : Fin n) (gs : Circuit (n+k+1)) (U : Unitary (n+k+1))
    {e : ℝ} (h : ‖op (eval gs) - op U‖ ≤ e) :
    ‖op (eval (place (wiring k i).toEmbedding gs)) - op (exchanged k i U)‖ ≤ e := by
  apply ContinuousLinearMap.opNorm_le_bound _ ((norm_nonneg _).trans h)
  intro ψ
  change ‖eval (place (wiring k i).toEmbedding gs) ψ - exchanged k i U ψ‖ ≤ _
  rw [exchange_eval,exchanged,exchanged]
  simp only [LinearIsometryEquiv.trans_apply,← map_sub,LinearIsometryEquiv.norm_map]
  have e' := ContinuousLinearMap.le_of_opNorm_le _ h (reindex (wiring k i) ψ)
  rw [LinearIsometryEquiv.norm_map] at e'
  exact e'

def sample (k : ℕ) (ψ : State (n+k+1)) (x : Bits n) (z : Bool) : ℂ :=
  ψ (join (fresh k x) (fun _ => z))

theorem swapped_join (k : ℕ) (i : Fin n) (x : Bits n) (z : Bool) :
    join (fresh k x) (fun _ => z) ∘ wiring k i =
      join (fresh k (Function.update x i z)) (fun _ => x i) := by
  funext j
  cases j using Fin.lastCases with
  | last => simp [wiring,fresh]
  | cast j =>
    by_cases h : j = i.castAdd k
    · subst j
      simp [wiring,fresh]
    · have h' : j.castSucc ≠ (i.castAdd k).castSucc := fun e => h (Fin.castSucc_injective _ e)
      rw [Function.comp_apply,wiring,swap_apply_of_ne_of_ne h' (Fin.castSucc_lt_last j).ne,
        join_old,join_old]
      unfold fresh
      split
      · next hj =>
        have hi : (⟨j.val,hj⟩ : Fin n) ≠ i := fun e => h (Fin.ext (congrArg (@Fin.val n) e))
        exact (Function.update_of_ne hi z x).symm
      · rfl

theorem sample_swap (k : ℕ) (i : Fin n) (ψ : State (n+k+1)) (x : Bits n) (z : Bool) :
    sample k (reindex (wiring k i) ψ) x z = sample k ψ (Function.update x i z) (x i) := by
  rw [sample,reindex_apply,swapped_join]
  rfl

/-- The exact output at one basis label, on a complete coherent slice.
There is no requirement on the input state. -/
theorem exchange_row (k : ℕ) (i : Fin n) (U : Unitary (n+k+1)) (θ : Bits n → ℝ)
    (h : ∀ x ψ, pair (fresh k x) (U ψ) = rot (θ x) (pair (fresh k x) ψ))
    (ψ : State (n+k+1)) (x : Bits n) (z : Bool) :
    sample k (exchanged k i U ψ) x z =
      (Real.cos (θ (Function.update x i z)) : ℂ) * sample k ψ x z +
      (Real.sin (θ (Function.update x i z)) : ℂ) *
        (if x i then sample k ψ (flip i x) z else -sample k ψ (flip i x) z) := by
  let v := reindex (wiring k i) ψ
  let y := Function.update x i z
  change sample k (reindex (wiring k i) (U v)) x z = _
  rw [sample_swap]
  change pair (fresh k y) (U v) (fun _ => x i) = _
  rw [h,rot_row]
  have e (b : Bits 1) : pair (fresh k y) v b = sample k ψ (Function.update x i (b 0)) z := by
    have hconst : b = fun _ => b 0 := funext fun j => congrArg b (Subsingleton.elim _ _)
    rw [hconst]
    change sample k (reindex (wiring k i) ψ) y (b 0) = _
    rw [sample_swap]
    simp [y]
  have hf : Function.update x i (!(x i)) = flip i x := by
    funext j
    by_cases hj : j = i
    · subst j; simp
    · simp [hj,flip]
  simp only [e,Function.update_eq_self,flip_self,hf]
  rfl

theorem clean_iff (n k : ℕ) (ψ : State (n+k+1)) :
    Clean n k ψ ↔ ∀ (w : Bits (n+k+1)) (i : Fin (n+k)), n ≤ i.val →
      w i.castSucc = true → ψ w = 0 := by
  constructor
  · intro h w i hi he
    obtain ⟨⟨v,t⟩,rfl⟩ := Rotation.split.symm.surjective w
    change join v t i.castSucc = true at he
    rw [join_old] at he
    have ne : fresh k (data (n := n) v) ≠ v := by
      intro e
      have := congrFun e i
      simp [fresh,hi.not_gt,he] at this
    exact congrArg (fun u : Qubit => u t) (h v ne)
  · intro h v ne
    have bad : ∃ i : Fin (n+k), n ≤ i.val ∧ v i = true := by
      by_contra! he
      apply ne
      funext i
      rw [fresh]
      split
      · rfl
      · next e => exact (Bool.eq_false_iff.mpr (he i (by omega))).symm
    obtain ⟨i,hi,hv⟩ := bad
    ext t
    exact h (join v t) i hi ((join_old _ _ _).trans hv)

theorem reindex_clean (i : Fin n) {ψ : State (n+k+1)} (h : Clean n k ψ) :
    Clean n k (reindex (wiring k i) ψ) := by
  rw [clean_iff] at h ⊢
  intro w j hj hw
  rw [reindex_apply]
  apply h _ j hj
  have e : j.castSucc ≠ (i.castAdd k).castSucc := by
    simp only [ne_eq,Fin.ext_iff,Fin.val_castSucc,Fin.val_castAdd]
    omega
  rw [Function.comp_apply,wiring,swap_apply_of_ne_of_ne e (Fin.castSucc_lt_last _).ne,hw]

theorem placed_clean (i : Fin n) (gs : Circuit (n+k+1))
    (h : ∀ ψ, Clean n k ψ → Clean n k (eval gs ψ)) (ψ : State (n+k+1))
    (hψ : Clean n k ψ) : Clean n k (eval (place (wiring k i).toEmbedding gs) ψ) := by
  rw [exchange_eval]
  exact reindex_clean i (h _ (reindex_clean i hψ))

end
end Fourier.CliffordT.Digit
