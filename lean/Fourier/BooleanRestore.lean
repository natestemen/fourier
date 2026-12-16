import Fourier.BooleanMultiply

/-!
# Word selection and restoring subtraction

Selection uses three Boolean instructions per digit. A trial subtraction
either retains its difference or restores the input according to the
borrow flag. The accepted bit is emitted separately. The operation is
total, including ties and subtraction of zero.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare

variable {n k w : ℕ} (p : Program n k) (c u v : Fin (n+k))

/-- Select the first bit on true and the second on false. -/
def chooseBit : Program n (k+3) :=
  let p₁ := p.snoc (.xor u v)
  let p₂ := p₁.snoc (.and c.castSucc (Fin.last (n+k)))
  p₂.snoc (.xor v.castSucc.castSucc (Fin.last (n+(k+1))))

theorem chooseBit_keeps : Keeps p (chooseBit p c u v) := by
  intro x i j e
  rw [show j = i.castSucc.castSucc.castSucc from Fin.ext e.symm]
  simp only [chooseBit,Program.values_old]

theorem chooseBit_new (x : Bits n) :
    (chooseBit p c u v).values x (Fin.last (n+(k+2))) =
      if p.values x c then p.values x u else p.values x v := by
  simp only [chooseBit,Program.values_new,Program.values_old,Op.read]
  cases p.values x c <;> cases p.values x u <;> cases p.values x v <;> rfl

theorem chooseBit_cost : (chooseBit p c u v).cost = p.cost + 19 := by
  have ne : c.castSucc ≠ Fin.last (n+k) := (Fin.castSucc_lt_last c).ne
  simp only [chooseBit,Program.cost,Op.cost,if_neg ne]

def selectWord (p : Program n k) (c : Fin (n+k)) :
    (w : ℕ) → Word w (n+k) → Word w (n+k) → Bundle n (k+3*w) w
  | 0, _, _ => ⟨p,Fin.elim0⟩
  | w+1, a, b =>
    let r := selectWord p c w (a ∘ Fin.castSucc) (b ∘ Fin.castSucc)
    let h := Nat.le_add_right k (3*w)
    let s := chooseBit r.program (lift h c) (lift h (a (Fin.last w))) (lift h (b (Fin.last w)))
    ⟨s,Fin.snoc (α := fun _ => Fin (n+(k+3*w+3))) (fun i => (r.digits i).castAdd 3)
       (Fin.last (n+(k+3*w+2)))⟩

variable (a b : Word w (n+k))

theorem select_keeps : Keeps p (selectWord p c w a b).program := by
  induction w with
  | zero => exact keeps_refl p
  | succ w ih =>
    rw [selectWord]
    exact (ih _ _).trans (chooseBit_keeps _ _ _ _) (Nat.le_add_right _ _)

theorem select_at (x : Bits n) (i : Fin w) :
    (selectWord p c w a b).program.values x ((selectWord p c w a b).digits i) =
      if p.values x c then p.values x (a i) else p.values x (b i) := by
  induction w with
  | zero => exact Fin.elim0 i
  | succ w ih =>
    have keep := select_keeps p c (a ∘ Fin.castSucc) (b ∘ Fin.castSucc)
    rw [selectWord]
    dsimp only
    cases i using Fin.lastCases with
    | cast i =>
      rw [Fin.snoc_castSucc]
      exact (chooseBit_keeps _ _ _ _ x _ _ rfl).trans (ih _ _ i)
    | last =>
      rw [Fin.snoc_last,chooseBit_new,keep.use,keep.use,keep.use]

theorem select_read (x : Bits n) :
    (selectWord p c w a b).number x =
      if p.values x c then read p a x else read p b x := by
  have f := funext (select_at p c a b x)
  unfold Bundle.number read
  unfold Function.comp
  rw [f]
  cases p.values x c <;> simp

theorem select_cost : (selectWord p c w a b).program.cost = p.cost + 19*w := by
  induction w with
  | zero => rfl
  | succ w ih =>
    rw [selectWord]
    dsimp only
    rw [chooseBit_cost,ih,Nat.mul_succ,Nat.add_assoc]

/-- Append one negation to a program. -/
theorem keeps_snoc (op : Op (n+k)) : Keeps p (p.snoc op) := by
  intro x i j e
  rw [show j = i.castSucc from Fin.ext e.symm,Program.values_old]

def trialEnd (k w : ℕ) := k + 5*w + 3*w + 1

theorem trialEnd_ge (k w : ℕ) : k ≤ trialEnd k w := by unfold trialEnd; omega

variable (z : Fin (n+k))

/-- z is a wire containing zero. The high bit of the returned result is
one exactly when the trial subtraction succeeded. -/
def trial : Result n (trialEnd k w) w :=
  let s := ripple true p z w a b
  let h := Nat.le_add_right k (5*w)
  let t := selectWord s.program s.flag w (lift h ∘ a) s.digits
  let g := Nat.le_add_right (k+5*w) (3*w)
  let q := t.program.snoc (.neg (lift g s.flag))
  ⟨q,fun i => (t.digits i).castSucc,Fin.last _⟩

theorem trial_keeps : Keeps p (trial p a b z).program := by
  exact ((ripple_keeps true p z a b).trans (select_keeps _ _ _ _) (Nat.le_add_right _ _)).trans
    (keeps_snoc _ _) (by omega)

theorem trial_cost : (trial p a b z).program.cost = p.cost + 42*w + 2 := by
  rw [trial]
  dsimp only
  erw [Program.cost,select_cost,ripple_cost]
  simp only [Op.cost]
  omega

private theorem trial_data (x : Bits n) :
    let s := ripple true p z w a b
    let d := trial p a b z
    d.low x = (if s.program.values x s.flag then read p a x else s.low x) ∧
    d.program.values x d.flag = !(s.program.values x s.flag) := by
  let s := ripple true p z w a b
  let h := Nat.le_add_right k (5*w)
  let t := selectWord s.program s.flag w (lift h ∘ a) s.digits
  let g := Nat.le_add_right (k+5*w) (3*w)
  have hc : Keeps p s.program := ripple_keeps true p z a b
  have ht : Keeps s.program t.program := select_keeps _ _ _ _
  have hw : (trial p a b z).low x = t.number x := by
    apply congrArg value
    funext i
    exact Program.values_old t.program (.neg (lift g s.flag)) x (t.digits i)
  have hu := select_read s.program s.flag (lift h ∘ a) s.digits x
  rw [hc.read] at hu
  refine ⟨hw.trans hu,?_⟩
  change (t.program.snoc (.neg (lift g s.flag))).values x (Fin.last _) = _
  erw [Program.values_new,Op.read,ht.use]

theorem trial_correct (x : Bits n) (hz : p.values x z = false) :
    let d := trial p a b z
    d.high x = (if read p b x ≤ read p a x then 1 else 0) ∧
    d.low x = (if read p b x ≤ read p a x then read p a x - read p b x else read p a x) := by
  let s := ripple true p z w a b
  have eq : read p a x + 2^w * (s.program.values x s.flag).toNat =
      s.low x + read p b x + (p.values x z).toNat := ripple_sub p z a b x
  have cap : s.low x < 2^w := value_lt _
  have hb : read p b x < 2^w := value_lt _
  obtain ⟨hl,hh⟩ := trial_data p a b z x
  change (trial p a b z).low x = (if s.program.values x s.flag then read p a x else s.low x) at hl
  change (trial p a b z).program.values x (trial p a b z).flag =
    !(s.program.values x s.flag) at hh
  dsimp only [Result.high]
  rw [hh,hl]
  rw [hz] at eq
  cases e : s.program.values x s.flag
  · have le : read p b x ≤ read p a x := by simp [e] at eq; omega
    simp [le,e] at eq ⊢
    omega
  · simp [e] at eq ⊢
    omega

end Fourier.CliffordT.Boolean.Arithmetic
