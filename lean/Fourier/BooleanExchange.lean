import Fourier.ComparatorLookup
import Fourier.BooleanDivide

/-!
# Record exchanges and their physical switch bits

A frame consists of wire references into an append-only Boolean tape.
A comparison reads only the indicated key fields and exchanges every
field. The borrow bit remains available on the tape, so answers can be
routed back in reverse order without redoing a comparison.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic
open Compare
variable {n k w d l : ℕ}

theorem borrow_lt (p : Program n k) (z : Fin (n+k)) (u v : Word d (n+k))
    (x : Bits n) (hz : p.values x z = false) :
    let r := ripple true p z d u v
    r.program.values x r.flag = decide (read p u x < read p v x) := by
  let r := ripple true p z d u v
  have eq : read p u x + 2^d * (r.program.values x r.flag).toNat =
      r.low x + read p v x + (p.values x z).toNat := ripple_sub p z u v x
  have cap : r.low x < 2^d := value_lt _
  change r.program.values x r.flag = _
  cases h : r.program.values x r.flag <;> simp [hz,h] at eq ⊢ <;> omega

structure Frame (n k w : ℕ) where
  tape : Program n k
  reg : ℕ → Word w (n+k)

namespace Frame

variable (f : Frame n k w)

def bits (x : Bits n) (i : ℕ) : Bits w := f.tape.values x ∘ f.reg i

def extend (q : Program n l) (le : k ≤ l) : Frame n l w :=
  ⟨q,fun i => lift le ∘ f.reg i⟩

theorem extend_bits {q : Program n l} (le : k ≤ l) (h : Keeps f.tape q) (x : Bits n) :
    (f.extend q le).bits x = f.bits x :=
  funext fun i => funext fun j => h.use le x (f.reg i j)

def muxEnd (k w : ℕ) := k+3*w+3*w

def mux (a b : ℕ) (flag : Fin (n+k)) : Frame n (muxEnd k w) w :=
  let l := selectWord f.tape flag w (f.reg b) (f.reg a)
  let h := Nat.le_add_right k (3*w)
  let r := selectWord l.program (lift h flag) w (lift h ∘ f.reg a) (lift h ∘ f.reg b)
  let e := Nat.le_add_right (k+3*w) (3*w)
  ⟨r.program,fun i => if i = a then lift e ∘ l.digits else
     if i = b then r.digits else lift (h.trans e) ∘ f.reg i⟩

theorem mux_keeps (a b : ℕ) (flag : Fin (n+k)) :
    Keeps f.tape (f.mux a b flag).tape :=
  (select_keeps f.tape flag (f.reg b) (f.reg a)).trans
    (select_keeps _ _ _ _) (Nat.le_add_right _ _)

def toggle (a b : ℕ) (flag : Bool) : Equiv.Perm ℕ :=
  if flag then Equiv.swap a b else Equiv.refl _

theorem toggle_symm (a b : ℕ) (c : Bool) : (toggle a b c).symm = toggle a b c := by
  cases c <;> simp [toggle]

theorem mux_bits (a b : ℕ) (flag : Fin (n+k)) (x : Bits n) :
    (f.mux a b flag).bits x = f.bits x ∘ toggle a b (f.tape.values x flag) := by
  let l := selectWord f.tape flag w (f.reg b) (f.reg a)
  let h := Nat.le_add_right k (3*w)
  let r := selectWord l.program (lift h flag) w (lift h ∘ f.reg a) (lift h ∘ f.reg b)
  let e := Nat.le_add_right (k+3*w) (3*w)
  have hl : Keeps f.tape l.program := select_keeps _ _ _ _
  have hr : Keeps l.program r.program := select_keeps _ _ _ _
  funext i j
  change r.program.values x ((if i = a then lift e ∘ l.digits else
      if i = b then r.digits else lift (h.trans e) ∘ f.reg i) j) =
    f.tape.values x (f.reg (toggle a b (f.tape.values x flag) i) j)
  by_cases ha : i = a
  · subst i
    rw [if_pos rfl,Function.comp_apply,hr.use]
    refine (select_at f.tape flag (f.reg b) (f.reg a) x j).trans ?_
    cases f.tape.values x flag <;> simp [toggle]
  rw [if_neg ha]
  by_cases hb : i = b
  · subst i
    rw [if_pos rfl]
    refine (select_at l.program (lift h flag) (lift h ∘ f.reg a) (lift h ∘ f.reg b) x j).trans ?_
    rw [Function.comp_apply,Function.comp_apply,hl.use,hl.use,hl.use]
    cases f.tape.values x flag <;> simp [toggle]
  rw [if_neg hb,Function.comp_apply,(hl.trans hr h).use]
  cases f.tape.values x flag <;> simp [toggle,Equiv.swap_apply_of_ne_of_ne ha hb]

def key (fields : Fin d → Fin w) (x : Bits w) : ℤ := value (x ∘ fields)

variable (fields : Fin d → Fin w) (g : Comparator.Gate) (z : Fin (n+k))

def test := ripple true f.tape z d (f.reg g.2 ∘ fields) (f.reg g.1 ∘ fields)

def next (k w d : ℕ) := muxEnd (k+5*d) w

theorem next_ge (k w d : ℕ) : k ≤ next k w d := by unfold next muxEnd; omega

def compareSwap : Frame n (next k w d) w :=
  let r := f.test fields g z
  (f.extend r.program (Nat.le_add_right _ _)).mux g.1 g.2 r.flag

def control : Fin (n+next k w d) :=
  lift (show k+5*d ≤ next k w d by unfold next muxEnd; omega) (f.test fields g z).flag

theorem test_keeps : Keeps f.tape (f.test fields g z).program := ripple_keeps _ _ _ _ _

theorem compare_keeps : Keeps f.tape (f.compareSwap fields g z).tape :=
  (f.test_keeps fields g z).trans
    ((f.extend (f.test fields g z).program (Nat.le_add_right _ _)).mux_keeps
      g.1 g.2 (f.test fields g z).flag) (Nat.le_add_right _ _)

theorem test_bit (x : Bits n) (hz : f.tape.values x z = false) :
    (f.test fields g z).program.values x (f.test fields g z).flag =
      Comparator.switch (key fields) g (f.bits x) := by
  refine (borrow_lt f.tape z (f.reg g.2 ∘ fields) (f.reg g.1 ∘ fields) x hz).trans ?_
  simp only [Comparator.switch,key,Int.ofNat_lt,read,bits,Function.comp_assoc]
  rfl

theorem control_bit (x : Bits n) (hz : f.tape.values x z = false) :
    (f.compareSwap fields g z).tape.values x (f.control fields g z) =
      Comparator.switch (key fields) g (f.bits x) := by
  let r := f.test fields g z
  let t := f.extend r.program (Nat.le_add_right _ _)
  exact ((t.mux_keeps g.1 g.2 r.flag).use
    (show k+5*d ≤ next k w d by unfold next muxEnd; omega) x r.flag).trans
    (f.test_bit fields g z x hz)

theorem compare_bits (x : Bits n) (hz : f.tape.values x z = false) :
    (f.compareSwap fields g z).bits x =
      Comparator.step (key fields) g (f.bits x) := by
  let r := f.test fields g z
  let t := f.extend r.program (Nat.le_add_right _ _)
  refine (t.mux_bits g.1 g.2 r.flag x).trans ?_
  change (f.extend r.program _).bits x ∘ toggle g.1 g.2 (r.program.values x r.flag) = _
  rw [f.extend_bits _ (f.test_keeps fields g z),show r.program.values x r.flag = _ from
    f.test_bit fields g z x hz]
  cases h : Comparator.switch (key fields) g (f.bits x) <;>
    simp [Comparator.step,toggle,h]

end Frame
end Fourier.CliffordT.Boolean.Arithmetic
