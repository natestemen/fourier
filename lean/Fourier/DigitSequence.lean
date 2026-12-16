import Fourier.DigitAmplitude

/-!
# Coherent sequential use of one angle tape

A block certificate includes global operator error and restoration of
the clean tape in both physical directions. Sequences use the same
qubits for all stages. Lists are in increasing digit order, so the
last listed operation acts first.
-/

namespace Fourier.CliffordT.Digit
open Rotation

variable {n k : ℕ} {ι : Type*}

structure Block (n k : ℕ) (gs : Circuit (n+k+1)) (U : Unitary (n+k+1))
    (e : ℝ) (P : ℕ) : Prop where
  price : gs.length ≤ P
  error : ‖op (eval gs) - op U‖ ≤ e
  forward : ∀ ψ, Clean n k ψ → Clean n k (eval gs ψ)
  backward : ∀ ψ, Clean n k ψ → Clean n k (eval (reverse gs) ψ)
  exactClean : ∀ ψ, Clean n k ψ → Clean n k (U ψ)

namespace Block
variable {gs hs : Circuit (n+k+1)} {U V : Unitary (n+k+1)} {e f : ℝ} {P Q : ℕ}

theorem inverse (h : Block n k gs U e P) :
    ‖op (eval (reverse gs)) - op U.symm‖ ≤ e := by
  rw [eval_reverse]
  exact inverse_error _ _ h.error

theorem relax (h : Block n k gs U e P) (he : e ≤ f) (hp : P ≤ Q) :
    Block n k gs U f Q :=
  ⟨h.price.trans hp,h.error.trans he,h.forward,h.backward,h.exactClean⟩

theorem chain (h : Block n k gs U e P) (j : Block n k hs V f Q) :
    Block n k (gs ++ hs) (U.trans V) (e+f) (P+Q) := by
  refine ⟨by rw [List.length_append]; exact Nat.add_le_add h.price j.price,?_,?_,?_,?_⟩
  · apply ContinuousLinearMap.opNorm_le_bound _
      (add_nonneg ((norm_nonneg _).trans h.error) ((norm_nonneg _).trans j.error))
    intro ψ
    change ‖eval (gs ++ hs) ψ - (U.trans V) ψ‖ ≤ _
    rw [eval_append,LinearIsometryEquiv.trans_apply,add_mul]
    refine (norm_sub_le_norm_sub_add_norm_sub _ (eval hs (U ψ)) _).trans (add_le_add ?_ ?_)
    · rw [← map_sub,LinearIsometryEquiv.norm_map]
      exact ContinuousLinearMap.le_of_opNorm_le _ h.error ψ
    · have a := ContinuousLinearMap.le_of_opNorm_le _ j.error (U ψ)
      rw [LinearIsometryEquiv.norm_map] at a
      exact a
  · intro ψ hc
    rw [eval_append]
    exact j.forward _ (h.forward ψ hc)
  · intro ψ hc
    rw [reverse_append,eval_append]
    exact h.backward _ (j.backward ψ hc)
  · exact fun ψ hc => j.exactClean _ (h.exactClean ψ hc)

theorem empty (n k : ℕ) : Block n k [] (LinearIsometryEquiv.refl ℂ _) 0 0 := by
  have e : eval (n := n+k+1) [] = LinearIsometryEquiv.refl ℂ _ := by
    ext ψ x
    rw [eval_nil]
    rfl
  exact ⟨le_rfl,by rw [e,sub_self,norm_zero],fun _ h => h,fun _ h => h,fun _ h => h⟩

end Block

def flatten {N : ℕ} (word : ι → Circuit N) : List ι → Circuit N
  | [] => []
  | i :: is => flatten word is ++ word i

noncomputable def product {N : ℕ} (U : ι → Unitary N) : List ι → Unitary N
  | [] => LinearIsometryEquiv.refl ℂ _
  | i :: is => (product U is).trans (U i)

theorem collect {word : ι → Circuit (n+k+1)} {U : ι → Unitary (n+k+1)}
    {e : ℝ} {P : ℕ} (h : ∀ i, Block n k (word i) (U i) e P) (is : List ι) :
    Block n k (flatten word is) (product U is) (is.length*e) (is.length*P) := by
  induction is with
  | nil => simpa only [List.length_nil,Nat.cast_zero,zero_mul] using Block.empty n k
  | cons i is ih =>
    rw [flatten,product,List.length_cons,Nat.cast_add,Nat.cast_one,add_mul,one_mul,Nat.add_mul,
      Nat.one_mul]
    exact ih.chain (h i)

theorem ideal_clean {b : ℕ} (p : Boolean.Program n k) (o : Fin b → Fin (n+k))
    (a : Fin b → ℝ) (θ : Bits n → ℝ) (ψ : State (n+k+1)) (h : Clean n k ψ) :
    Clean n k (ideal p o a θ ψ) := by
  intro w hw
  rw [ideal,pair_direct,h w hw,map_zero]

theorem exchanged_clean (i : Fin n) (U : Unitary (n+k+1))
    (h : ∀ ψ, Clean n k ψ → Clean n k (U ψ)) (ψ : State (n+k+1))
    (hψ : Clean n k ψ) : Clean n k (exchanged k i U ψ) :=
  reindex_clean i (h _ (reindex_clean i hψ))

theorem Block.placeAt {gs : Circuit (n+k+1)} {U : Unitary (n+k+1)} {e : ℝ} {P : ℕ}
    (h : Block n k gs U e P) (i : Fin n) :
    Block n k (place (wiring k i).toEmbedding gs) (exchanged k i U) e P := by
  refine ⟨by rw [place_length]; exact h.price,exchange_error k i _ _ h.error,
    placed_clean i _ h.forward,?_,exchanged_clean i _ h.exactClean⟩
  rw [← place_reverse]
  exact placed_clean i _ h.backward

end Fourier.CliffordT.Digit
