import Fourier.BooleanExchange
import Fourier.RankReplay

/-!
# Boolean program for signed permutation transfer

The first frame is sorted. The saved comparison bits control the
exchanges of the second frame in reverse order. The last wire
tracks parity. No rank permutation or switching table is supplied.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Transfer
open Comparator Frame Exterior.Rank

structure Pair (n k w : ℕ) where
  left : Frame n k w
  right : ℕ → Word w (n+k)
  sign : Fin (n+k)

variable {n k w : ℕ} (T : Pair n k w)

def Pair.back (T : Pair n k w) : Frame n k w := ⟨T.left.tape,T.right⟩

def Pair.view (T : Pair n k w) (x : Bits n) :=
  (T.left.bits x,T.back.bits x,T.left.tape.values x T.sign)

def backEnd (k w : ℕ) := muxEnd k w + 1

def rewind (g : Comparator.Gate) (b : Fin (n+k)) : Pair n (backEnd k w) w :=
  let r := T.back.mux g.1 g.2 b
  let le : k ≤ muxEnd k w := by unfold muxEnd; omega
  let p := r.tape.snoc (.xor (lift le b) (lift le T.sign))
  ⟨T.left.extend p (le.trans (Nat.le_succ _)),fun i => Fin.castSucc ∘ r.reg i,
    Fin.last _⟩

theorem rewind_keeps (g : Comparator.Gate) (b : Fin (n+k)) :
    Keeps T.left.tape (rewind T g b).left.tape :=
  (T.back.mux_keeps g.1 g.2 b).trans (keeps_snoc _ _) (by unfold muxEnd; omega)

def unstep {A : Type} (g : Comparator.Gate) (b : Bool) (v : (ℕ → A) × (ℕ → A) × Bool) :=
  (v.1,v.2.1 ∘ Exterior.Rank.flip g b,b ^^ v.2.2)

theorem rewind_view (g : Comparator.Gate) (b : Fin (n+k)) (x : Bits n) :
    (rewind T g b).view x = unstep g (T.left.tape.values x b) (T.view x) := by
  let r := T.back.mux g.1 g.2 b
  have le : k ≤ muxEnd k w := by unfold muxEnd; omega
  have keep : Keeps T.left.tape r.tape := T.back.mux_keeps _ _ _
  have hk := rewind_keeps T g b
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · exact T.left.extend_bits _ hk x
  · have e : (rewind T g b).back.bits x = r.bits x :=
      funext fun i => funext fun j => Program.values_old _ _ _ _
    exact e.trans (T.back.mux_bits g.1 g.2 b x)
  · change (r.tape.snoc (.xor (lift le b) (lift le T.sign))).values x (Fin.last _) = _
    refine (Program.values_new r.tape (.xor (lift le b) (lift le T.sign)) x).trans ?_
    exact congrArg₂ Bool.xor (keep.use le x b) (keep.use le x T.sign)

def count (w : ℕ) : Net → ℕ → ℕ
  | [],k => k
  | _::s,k => backEnd (count w s (next k w w)) w

theorem count_eq (w : ℕ) (s : Net) (k : ℕ) :
    count w s k = k + s.length*(17*w+1) := by
  induction s generalizing k with
  | nil => simp [count]
  | cons g s ih =>
    rw [count,backEnd,muxEnd,ih,next,muxEnd,List.length_cons]
    ring

theorem count_ge (w : ℕ) (s : Net) (k : ℕ) : k ≤ count w s k := by rw [count_eq]; omega

def plan : (s : Net) → {k : ℕ} → Frame n k w → (ℕ → Word w (n+k)) → Fin (n+k) →
    Pair n (count w s k) w
  | [],_,f,d,z => ⟨f,d,z⟩
  | g::s,k,f,d,z =>
    let r := f.compareSwap id g z
    let e := next_ge k w w
    let u := plan s r (fun i => lift e ∘ d i) (lift e z)
    rewind u g (lift (count_ge w s (next k w w)) (f.control id g z))

variable (s : Net) (f : Frame n k w) (d : ℕ → Word w (n+k)) (z : Fin (n+k))

theorem keeps : Keeps f.tape (plan s f d z).left.tape := by
  induction s generalizing k with
  | nil => exact keeps_refl _
  | cons g s ih =>
    rw [plan]
    exact (f.compare_keeps id g z).trans
      ((ih _ _ _).trans (rewind_keeps _ _ _) (count_ge _ _ _)) (next_ge _ _ _)

theorem plan_view (x : Bits n) (hz : f.tape.values x z = false) :
    (plan s f d z).view x =
      braid (key id) s (f.bits x) (fun i => f.tape.values x ∘ d i) := by
  induction s generalizing k with
  | nil => exact Prod.ext rfl (Prod.ext rfl hz)
  | cons g s ih =>
    let e := next_ge k w w
    let r := f.compareSwap id g z
    let u := fun i => lift e ∘ d i
    have a : Keeps f.tape r.tape := f.compare_keeps _ _ _
    have b : (plan s r u (lift e z)).left.tape.values x
        (lift (count_ge w s _) (f.control id g z)) = switch (key id) g (f.bits x) :=
      ((keeps s r u (lift e z)).use _ x _).trans (f.control_bit _ _ _ x hz)
    have c : (fun i => r.tape.values x ∘ u i) = (fun i => f.tape.values x ∘ d i) :=
      funext fun i => funext fun j => a.use e x (d i j)
    refine (rewind_view (plan s r u (lift e z)) g
      (lift (count_ge w s _) (f.control id g z)) x).trans ?_
    have hr : r.bits x = step (key id) g (f.bits x) := f.compare_bits id g z x hz
    rw [b,ih _ _ _ ((a.use e x z).trans hz),c,hr,braid]
    cases t : switch (key id) g (f.bits x) <;>
      simp only [step,t,unstep,Exterior.Rank.flip, Bool.false_eq_true,↓reduceIte]
    rfl

end Fourier.CliffordT.Boolean.Arithmetic.Transfer
