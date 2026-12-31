import Fourier.StaircaseCauchyMoveScan

/-!
# Detect a surviving endpoint by adjacent key and two nonzero tests
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move
open Compact.Form

namespace Match
variable {I : Type}

def same : {d : ℕ} → (Fin d → Compact.Form I) → (Fin d → Compact.Form I) → Compact.Form I
  | 0,_,_ => .lit true
  | _+1,u,v => both (plus (.lit true) (plus (u 0) (v 0))) (same (u ∘ Fin.succ) (v ∘ Fin.succ))

def no (x : Compact.Form I) := plus (.lit true) x

theorem equal {d : ℕ} (u v : Fin d → Compact.Form I) (x : I → Bool) :
    (same u v).eval x = true ↔ Compare.value (eval x ∘ u) = Compare.value (eval x ∘ v) := by
  induction d with
  | zero =>
    rw [Digit.value_injective.eq_iff]
    exact iff_of_true rfl (funext fun i => Fin.elim0 i)
  | succ d ih =>
    have e (a b : Bool) : (true ^^ (a ^^ b)) = true ↔ a = b := by cases a <;> cases b <;> decide
    rw [same,eval_both,Bool.and_eq_true,eval_plus,eval_lit,eval_plus,e,ih,
      Digit.value_injective.eq_iff,Digit.value_injective.eq_iff]
    constructor
    · rintro ⟨h,k⟩
      funext i
      cases i using Fin.cases with
      | zero => exact h
      | succ i => exact congrFun k i
    · exact fun h => ⟨congrFun h 0,funext fun i => congrFun h i.succ⟩

theorem cost {d : ℕ} (u v : Fin d → Compact.Form I)
    (a : ∀ i, (u i).gates = 0) (b : ∀ i, (v i).gates = 0) :
    (same u v).gates = 3*d := by
  induction d with
  | zero => rfl
  | succ d ih =>
    rw [same,both,plus,plus,gates,gates,gates,gates,a,b,ih (u ∘ Fin.succ) (v ∘ Fin.succ) (fun i => a _) (fun i => b _)]
    omega

end Match

def row (a : Plan) (i : Lane a) (b : Bool) (j : Fin a.d) : Compact.Form (Data a) :=
  .pin (i,b,j)

def unique (a : Plan) (i : Lane a) : Compact.Form (Data a) :=
  if e : i.val+1 < bins a then Match.no (Match.same (row a i false) (row a ⟨_,e⟩ false))
  else .lit true

def nonzero (a : Plan) (i : Lane a) (b : Bool) : Compact.Form (Data a) :=
  Match.no (Match.same (row a i b) (fun _ => .lit false))

def gate (a : Plan) (i : Lane a) :=
  both (both (unique a i) (nonzero a i false)) (nonzero a i true)

def read (a : Plan) (x : Data a → Bool) (b : Bool) (i : Lane a) :=
  Compare.value (fun j => x (i,b,j))

theorem price (a : Plan) (i : Lane a) : (gate a i).gates ≤ 9*a.d+5 := by
  have u : (unique a i).gates ≤ 3*a.d+1 := by
    rw [unique]
    split
    · rw [Match.no,plus,gates,gates,Match.cost _ _ (fun _ => rfl) (fun _ => rfl)]
      omega
    · exact Nat.zero_le _
  have z (b : Bool) : (nonzero a i b).gates = 3*a.d+1 := by
    rw [nonzero,Match.no,plus,gates,gates,Match.cost _ _ (fun _ => rfl) (fun _ => rfl)]
    omega
  rw [gate,both,both,gates,gates,z,z]
  omega

theorem zero_check (a : Plan) (x : Data a → Bool) (i : Lane a) (b : Bool) :
    (nonzero a i b).eval x = true ↔ 0 < read a x b i := by
  have e : Compare.value (fun _ : Fin a.d => false) = 0 := by simp [value_sum]
  simp only [nonzero,Match.no,eval_plus,eval_lit,Bool.true_xor,Bool.not_eq_true',
    ← Bool.not_eq_true,Match.equal]
  exact (show read a x b i ≠ Compare.value (fun _ : Fin a.d => false) ↔ _ by rw [e,Nat.pos_iff_ne_zero])

theorem boundary (a : Plan) (x : Data a → Bool) (i : Lane a) (order : Monotone (read a x false)) :
    (unique a i).eval x = true ↔ Last (read a x false) i := by
  rw [unique]
  split
  · next e =>
    simp only [Match.no,eval_plus,eval_lit,Bool.true_xor,Bool.not_eq_true',
      ← Bool.not_eq_true,Match.equal]
    let j : Lane a := ⟨_,e⟩
    change read a x false i ≠ read a x false j ↔ _
    constructor
    · intro ne k h
      by_contra! gt
      exact ne (le_antisymm (order (show i ≤ j from Nat.le_succ _))
        ((order (show j ≤ k from gt)).trans_eq h))
    · intro h eq
      exact Nat.not_succ_le_self i.val (h j eq.symm)
  · next e =>
    exact iff_of_true rfl (fun j _ => by apply Fin.le_def.mpr; omega)

def Survives (E : YoungDiagram) (k : ℕ) := 0 < k ∧ 0 < drop E k

variable {a : Plan} {D E : YoungDiagram} {A : ListAt a} {P : Changes a} {inc : ℕ}
    (hd : 0 < a.d) (ha : Describes a D A) (hp : Delta a D E P) (small : D.card < 2^a.d)
    (endFit : E.card < 2^a.d) (incFit : inc < 2^a.d) (area : D.card + inc ≡ E.card [MOD 2^a.d])

include ha hp small endFit in
theorem gate_correct (i : Lane a) :
    let u := keys a hd D A inc P
    (gate a i).eval ((page a hd).read (input a D A inc P)) = true ↔
      Last u i ∧ Survives E (u i) := by
  let x := (page a hd).read (input a D A inc P)
  have eq : read a x false = keys a hd D A inc P := funext (key_read hd ha hp small)
  have ord : Monotone (read a x false) := by rw [eq]; exact key_order hd ha hp small
  rw [gate,eval_both,Bool.and_eq_true,eval_both,Bool.and_eq_true,boundary _ _ _ ord,
    zero_check,zero_check,eq]
  constructor
  · rintro ⟨⟨l,p⟩,q⟩
    exact ⟨l,p,q.trans_eq (payload_read hd ha hp small endFit i l p)⟩
  · rintro ⟨l,p,q⟩
    exact ⟨⟨l,p⟩,q.trans_eq (payload_read hd ha hp small endFit i l p).symm⟩

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
