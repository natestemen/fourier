import Fourier.RankBanks

/-!
# A clean signed transfer with one fixed word for all lengths

On distinct keys the output contains the permuted data and the
sorted keys. These two banks in the opposite order satisfy the same
promise, so a second evaluation clears the input. The phase is the
sign of the transferred permutation, including degree zero.
-/

noncomputable section
namespace Fourier.CliffordT.Boolean.Arithmetic.Transfer
open Frame Exterior.Rank Comparator Involution

variable {h w k : ℕ}
abbrev Sorted (w k : ℕ) := Exterior.Rank.Array (Frame.key (id : Fin w → Fin w)) k

variable (v u : Sorted w k) (σ : Equiv.Perm (Fin k)) (hk : k ≤ 2^h)

include hk in
theorem computed :
    let T := compiled h w
    let x := pack h w (v.rows σ) (u.rows 1)
    T.left.tape.answer (extract h w T) x = pack h w (u.rows σ) (v.rows 1) ∧
      factor (T.left.tape.values x T.sign) = Exterior.phase σ := by
  intro T x
  have hv := plan_view (sort h id) (left h w) (right h w) (last h w) x
    (last_at h w _ _)
  rw [left_at v σ hk] at hv
  have rEq : (fun i => (left h w).tape.values x ∘ right h w i) = u.rows 1 :=
    right_at u 1 hk _
  rw [rEq] at hv
  obtain ⟨leftEq,rightEq,signEq⟩ := Exterior.Rank.sorted v σ u hk
  rw [← hv] at leftEq rightEq signEq
  refine ⟨?_,signEq⟩
  exact (extracted h w _ _).trans (congrArg₂ (pack h w) rightEq leftEq)

def wires (h w : ℕ) := width h w + scratch h w + width h w

def circuit (h w : ℕ) : Circuit (wires h w) :=
  let T := compiled h w
  Involution.word T.left.tape (extract h w T) T.sign

def before (h : ℕ) : State (wires h w) :=
  ket (scratch h w) (pack h w (v.rows σ) (u.rows 1)) (zero _)

def after (h : ℕ) : State (wires h w) :=
  ket (scratch h w) (zero _) (pack h w (u.rows σ) (v.rows 1))

include hk in
theorem signed_transfer :
    eval (circuit h w) (before v u σ h) = Exterior.phase σ • after v u σ h := by
  let T := compiled h w
  obtain ⟨a,p⟩ := computed v u σ hk
  exact (Involution.transfer T.left.tape (extract h w T) T.sign _ _ a
    (computed u v σ hk).1).trans (congrArg (· • after v u σ h) p)

theorem workspace (h w : ℕ) : scratch h w ≤ 2^h*h^2*(17*w+1) := by
  rw [scratch,count_eq,zero_add]
  exact Nat.mul_le_mul_right _ (sort_price _ _)

theorem gates (h w : ℕ) :
    (circuit h w).length ≤ 90*(2^h*h^2*(17*w+1)) + 2*width h w + 1 :=
  (price _ _ _).trans (by gcongr; exact workspace h w)

end Fourier.CliffordT.Boolean.Arithmetic.Transfer
