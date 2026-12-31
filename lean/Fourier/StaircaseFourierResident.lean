import Fourier.StaircaseFourierSocketAction

/-!
# Public routing trees with a shared processor

The existing trees determine all gathering and control instructions.
The public leaf label selects a word on the requested records and a
fixed, possibly much larger, processor. Neither selection nor the
placement of the processor depends on the input.
-/
noncomputable section
open scoped Classical
namespace Fourier.Staircase.Routing.Resident
open CliffordT

variable {n t m r w l q k : ℕ}
variable {s D C h : ℕ}

abbrev Instruction (r w : ℕ) := ∀ a : ℕ, Circuit (a*r) → Circuit (a*r+w)

def direct (U : Instruction r w) (φ : Equiv.Perm (Fin m))
    (es : List (Event m r)) : Circuit (m*r+w) :=
  es.flatMap fun e => place (ports r w (e.addr.trans φ.toEmbedding)) (U e.arity e.word)

variable (U : Instruction r w) (φ : Equiv.Perm (Fin m))

theorem direct_append (es fs : List (Event m r)) :
    direct U φ (es++fs) = direct U φ es ++ direct U φ fs := List.flatMap_append

theorem direct_shift (N : Node n m r D C t) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) (es : List (Event m r)) :
    direct U ((N.order x hz).trans φ) (es.map (N.shifted x hz)) = direct U φ es := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    have h : (N.shifted x hz e).addr.trans ((N.order x hz).trans φ).toEmbedding =
        e.addr.trans φ.toEmbedding := by
      apply Function.Embedding.ext
      intro i
      exact congrArg φ ((N.order x hz).apply_symm_apply (e.addr i))
    unfold direct at *
    rw [List.map_cons,List.flatMap_cons,List.flatMap_cons,h,ih]
    rfl

theorem move (N : Node n m r D C t) (small : t ≤ s) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) (v : State (m*r+w)) :
    eval (extend w (N.word small)) (store (tape s D C) r w x φ v) =
      store (tape s D C) r w x ((N.order x hz).trans φ) v := by
  apply install
  intro a
  rw [N.moves small x hz]
  have eq : pack m (records (w := w) (r := r) φ a ∘ N.route x) =
      pack m (records (w := w) (r := r) ((N.order x hz).trans φ) a) := by
    funext i
    obtain ⟨⟨i,j⟩,rfl⟩ := finProdFinEquiv.surjective i
    have hi : N.route x i.val < m := (N.order x hz i).isLt
    simp only [pack,Equiv.symm_apply_apply,Function.comp_apply,records,dif_pos hi,
      dif_pos i.isLt]
    rfl
  rw [image,image,eq]

theorem prepare {x z : Bits n} (A : Circuit n) (labels : eval A (ket x) = ket z)
    (v : State (m*r+w)) :
    eval (extend w (Boolean.onFront t (m*r) A)) (store t r w x φ v) = store t r w z φ v := by
  apply install
  intro a
  exact Boolean.onFront_action labels _ _

def wrap (a b : Circuit n) := a ++ b ++ CliffordT.reverse a

theorem wrap_eval {a b : Circuit n} {L E : State q →ₗᵢ[ℂ] State n} {u v : State q}
    (before : ∀ y, eval a (L y) = E y) (core : eval b (E u) = E v) :
    eval (wrap a b) (L u) = L v := by
  rw [wrap,eval_append,eval_append,before,core,eval_reverse]
  exact (eval a).symm_apply_eq.mpr (before v).symm

def runTree (cap : k ≤ m) : {h t : ℕ} → Tree n m r D C k h t →
    2^h*k ≤ t → t ≤ s → Circuit (n+tape s D C+m*r+w)
  | _,_,.leaf N label,_,small =>
    wrap (extend w (N.word small))
      (place (pin (n+tape s D C) r w (front cap)) (U k label))
  | h+1,_,.split N A l q,room,small =>
    let labels := extend w (Boolean.onFront (tape s D C) (m*r) A.word)
    have next : 2^h*k ≤ 2^(h+1)*k :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))
    let kids := runTree cap l next (room.trans small) ++ runTree cap q next (room.trans small)
    wrap (extend w (N.word small)) (wrap labels kids)

end Fourier.Staircase.Routing.Resident
