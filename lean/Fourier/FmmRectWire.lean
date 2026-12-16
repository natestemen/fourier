import Fourier.FmmRectCode
import Fourier.FmmWireParts
import Fourier.BooleanLoop

/-!
# Compiling rectangle descriptors on arbitrary labels

Each descriptor is public. A source row or column is supplied as an
arbitrary wire selection and the output remains a wire selection on
the extended Boolean tape. The distinguished-column marker occupies
one bit beyond the ordinary coordinate. Invalid input labels have
total semantics, so compiling a lookup does not require a promise.
-/

namespace Fourier.Fmm.Rect
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Shared Operands
variable {n k m d h : ℕ}

def key (isRow : Bool) (t : Tag d) (v : Bits (d+1)) : Bits (d+4+1) :=
  let u := value (v ∘ Fin.castSucc)
  code _ (if isRow then rowKey t u else colKey t u)
    (if isRow then t.isNone else v (Fin.last _))

theorem key_row (t : Tag d) {u : ℕ} (hu : u < 2^d) :
    key true t (address d (some u)) = row t u := by
  simp [address,key,code_low,Digit.binary_value _ _ hu,row]

theorem key_col (t : Tag d) {u : Option ℕ} (hu : u.getD 0 < 2^d) :
    key false t (address d u) = col t u := by
  simp only [address,key,code_low,Digit.binary_value _ _ hu,col]
  simp [code]

def mark (a : Word m n) (b : Fin n) : Word (m+1) n :=
  Fin.snoc (α := fun _ => Fin n) a b

theorem mark_eq (P : Program n k) (x : Bits n) (a : Word m (n+k)) (b : Fin (n+k))
    {u : ℕ} (ha : read P a x = u) : P.values x ∘ mark a b = code _ u (P.values x b) := by
  have hu : u < 2^m := ha ▸ (show read P a x < 2^m from value_lt _)
  have he : P.values x ∘ a = Digit.binary m u :=
    Digit.value_injective (ha.trans (Digit.binary_value _ _ hu).symm)
  funext j
  cases j using Fin.lastCases with
  | last => simp [mark,code]
  | cast i => simpa [mark,code] using congrFun he i

variable (P : Program n k) (z one : Fin (n+k)) (w : Word (d+1) (n+k))

def near (carry : Bool) :=
  ripple false P (if carry then one else z) (d+4)
    (pad z (w ∘ Fin.castSucc) (by omega)) (fun _ => z)

theorem near_correct (c : Bool) (x : Bits n)
    (hz : P.values x z = false) (ho : P.values x one = true) :
    (near P z one w c).low x = read P (w ∘ Fin.castSucc) x + c.toNat := by
  have e := ripple_mod P (if c then one else z)
    (pad z (w ∘ Fin.castSucc) (show d ≤ d+4 by omega)) (fun _ => z) x
  rw [pad_read _ _ _ _ _ hz,read_zeros _ _ _ hz,add_zero,
    show P.values x (if c then one else z) = c by cases c <;> simp [hz,ho]] at e
  apply e.eq_of_lt_of_lt (value_lt _)
  have u : read P (w ∘ Fin.castSucc) x < 2^d := value_lt _
  rw [pow_add]
  cases c <;> simp <;> omega

def stop : Tag d → ℕ → ℕ
  | none,k => k
  | some (.inl _),k => k+5*(d+4)
  | some (.inr _),k => headerEnd k d

theorem stop_ge (t : Tag d) (l : ℕ) : l ≤ stop t l := by
  rcases t with _|(_|_)
  · exact le_rfl
  · exact Nat.le_add_right _ _
  · exact header_ge _ _

theorem stop_price (t : Tag d) (l : ℕ) : stop t l ≤ l+11*(d+4) := by
  rcases t with _|(_|_) <;> simp only [stop,headerEnd] <;> omega

def atom (isRow : Bool) : (t : Tag d) → Ports (Fin (d+4+1)) n (stop t k)
  | none => ⟨P,mark (fun _ => z) (if isRow then one else w (Fin.last d))⟩
  | some (.inl b) =>
    let r := near P z one w (if isRow then b else !b)
    ⟨r.program,mark r.digits (lift (Nat.le_add_right k (5*(d+4)))
      (if isRow then z else w (Fin.last d)))⟩
  | some (.inr b) =>
    let r := headers b P z one (w ∘ Fin.castSucc)
    ⟨r.tape,mark ((if isRow then r.target else r.source) ∘ Fin.succ)
      (lift (header_ge k d) (if isRow then z else w (Fin.last d)))⟩

theorem atom_keeps (isRow : Bool) (t : Tag d) : Keeps P (atom P z one w isRow t).tape := by
  rcases t with _|(_|_)
  · exact keeps_refl P
  · exact ripple_keeps _ _ _ _ _
  · exact headers_keeps _ _ _ _ _

theorem tail_number (Q : Program n k) (x : Bits n)
    (a : Word (m+1) (n+k)) : read Q (a ∘ Fin.succ) x = read Q a x / 2 := by
  have he := value_first (Q.values x ∘ a)
  have e : read Q a x = (Q.values x (a 0)).toNat + 2 * read Q (a ∘ Fin.succ) x := he
  rw [e]
  cases Q.values x (a 0) <;> simp
  omega

theorem atom_correct (isRow : Bool) (t : Tag d) (x : Bits n)
    (hz : P.values x z = false) (ho : P.values x one = true) :
    (atom P z one w isRow t).bits x = key isRow t (P.values x ∘ w) := by
  have keep := atom_keeps P z one w isRow t
  rcases t with _|(b|b)
  · simp only [Ports.bits,atom,key,rowKey,colKey,ite_self]
    refine (mark_eq _ _ _ _ (read_zeros P x z hz (d+4))).trans ?_
    cases isRow <;> simp [ho]
  · let r := near P z one w (if isRow then b else !b)
    let e := Nat.le_add_right k (5*(d+4))
    have hs : r.program.values x (lift e (if isRow then z else w (Fin.last d))) =
        P.values x (if isRow then z else w (Fin.last d)) := keep.use _ x _
    change r.program.values x ∘ mark r.digits (lift e (if isRow then z else w (Fin.last d))) = _
    rw [mark_eq _ _ _ _ (near_correct P z one w _ x hz ho),hs]
    cases isRow <;> simp [key,rowKey,colKey,hz,Arithmetic.read,Function.comp_def]
  · let r := headers b P z one (w ∘ Fin.castSucc)
    let e := header_ge k d
    have hs : r.tape.values x (lift e (if isRow then z else w (Fin.last d))) =
        P.values x (if isRow then z else w (Fin.last d)) := keep.use _ x _
    have g := headers_correct b P z one (w ∘ Fin.castSucc) x hz ho
    have hk : read r.tape ((if isRow then r.target else r.source) ∘ Fin.succ) x =
        (if isRow then b.requestKey else b.sourceKey) (read P (w ∘ Fin.castSucc) x) := by
      rw [tail_number]
      cases isRow
      · simp only [Bool.false_eq_true,if_false,r,g.1]; omega
      · simp only [if_true,r,g.2]; omega
    change r.tape.values x ∘ mark _ (lift e (if isRow then z else w (Fin.last d))) = _
    refine (mark_eq _ _ _ _ hk).trans ?_
    rw [hs]
    cases isRow <;> simp [key,rowKey,colKey,hz,Arithmetic.read,Function.comp_def]

end Fourier.Fmm.Rect
