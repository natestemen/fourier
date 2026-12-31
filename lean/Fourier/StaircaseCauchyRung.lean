import Fourier.BooleanBatch

/-!
# Arithmetic at a common plateau of two diagrams

The two borrow flags decide which orientation can charge this
interval. Two further ripples form the translated key S+o-lo.
All four computations are retained on the Boolean tape so the
entire query can later be uncomputed.
-/

namespace Fourier.Staircase.Cauchy.Cuts.Rung
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
variable {n k d : ℕ}

abbrev Field (d : ℕ) := Fin d ⊕ Bool

def cost (d k : ℕ) := k+5*d+5*d+5*d+5*d

def step (k d : ℕ) : k ≤ k+5*d := Nat.le_add_right _ _

structure Args (d n : ℕ) where
  z : Fin n
  lo : Word d n
  r : Word d n
  s : Word d n
  origin : Word d n

def Args.move {l : ℕ} (u : Args d (n+k)) (h : k ≤ l) : Args d (n+l) :=
  ⟨lift h u.z, lift h ∘ u.lo, lift h ∘ u.r, lift h ∘ u.s, lift h ∘ u.origin⟩

def run (P : Program n k) (u : Args d (n+k)) : Ports (Field d) n (cost d k) :=
  let a := ripple true P u.z d u.r u.s
  let v := u.move (step k d)
  let b := ripple true a.program v.z d v.s v.r
  let w := v.move (step (k+5*d) d)
  let c := ripple false b.program w.z d w.s w.origin
  let t := w.move (step (k+5*d+5*d) d)
  let e := ripple true c.program t.z d c.digits t.lo
  ⟨e.program,Sum.elim e.digits fun gt =>
    if gt then lift (show k+5*d+5*d ≤ cost d k by unfold cost; omega) b.flag
    else lift (show k+5*d ≤ cost d k by unfold cost; omega) a.flag⟩

theorem kept (P : Program n k) (u : Args d (n+k)) : Keeps P (run P u).tape :=
  (ripple_keeps _ _ _ _ _).trans ((ripple_keeps _ _ _ _ _).trans
    ((ripple_keeps _ _ _ _ _).trans (ripple_keeps _ _ _ _ _) (step _ _))
      (step _ _)) (step _ _)

structure Known (P : Program n k) (u : Args d (n+k)) (x : Bits n) (l r s o : ℕ) : Prop where
  z : P.values x u.z = false
  lo : read P u.lo x = l
  left : read P u.r x = r
  right : read P u.s x = s
  origin : read P u.origin x = o

variable {P : Program n k} {u : Args d (n+k)} {x : Bits n} {l r s o : ℕ}

theorem Known.move {j : ℕ} {Q : Program n j} (v : Known P u x l r s o) (h : k ≤ j)
    (e : Keeps P Q) : Known Q (u.move h) x l r s o :=
  ⟨(e.use h x _).trans v.z,(e.read h x _).trans v.lo,(e.read h x _).trans v.left,
    (e.read h x _).trans v.right,(e.read h x _).trans v.origin⟩

def Spec (l r s o : ℕ) (out : Field d → Bool) :=
  Compare.value (out ∘ Sum.inl) = s+o-l ∧
    out (.inr false) = decide (r < s) ∧ out (.inr true) = decide (s < r)

theorem correct (p : Known P u x l r s o) (low : l ≤ o) (high : s+o < 2^d) :
    Spec l r s o ((run P u).bits x) := by
  let a := ripple true P u.z d u.r u.s
  let v := u.move (step k d)
  let b := ripple true a.program v.z d v.s v.r
  let w := v.move (step (k+5*d) d)
  let c := ripple false b.program w.z d w.s w.origin
  let t := w.move (step (k+5*d+5*d) d)
  let e := ripple true c.program t.z d c.digits t.lo
  have v' : Known a.program v x l r s o := p.move (step k d) (ripple_keeps _ _ _ _ _)
  have keepB : Keeps a.program b.program := ripple_keeps _ _ _ _ _
  have keepC : Keeps b.program c.program := ripple_keeps _ _ _ _ _
  have keepE : Keeps c.program e.program := ripple_keeps _ _ _ _ _
  have w' : Known b.program w x l r s o := v'.move (step _ _) keepB
  have t' : Known c.program t x l r s o := w'.move (step _ _) keepC
  refine ⟨?_,?_,?_⟩
  · have add : c.low x = s+o := by
      have hc : c.low x ≡ read b.program w.s x + read b.program w.origin x +
          (b.program.values x w.z).toNat [MOD 2^d] := ripple_mod _ _ _ _ _
      rw [w'.right,w'.origin,w'.z,Bool.toNat_false,Nat.add_zero] at hc
      exact Nat.ModEq.eq_of_lt_of_lt hc (Compare.value_lt _) high
    have sub : c.low x + 2^d * e.high x =
        e.low x + read c.program t.lo x + (c.program.values x t.z).toNat :=
      ripple_sub _ _ _ _ _
    rw [add,t'.lo,t'.z,Bool.toNat_false,Nat.add_zero] at sub
    have noBorrow : e.high x = 0 := by
      have h : e.program.values x e.flag = decide (c.low x < read c.program t.lo x) :=
        borrow_lt _ _ _ _ _ t'.z
      rw [add,t'.lo,decide_eq_false (by omega)] at h
      exact congrArg Bool.toNat h
    rw [noBorrow,Nat.mul_zero,Nat.add_zero] at sub
    change e.low x = s+o-l
    omega
  · have h : a.program.values x a.flag = decide (read P u.r x < read P u.s x) :=
      borrow_lt _ _ _ _ _ p.z
    rw [p.left,p.right] at h
    exact ((keepB.trans (keepC.trans keepE (step _ _)) (step _ _)).use
      (by omega) x a.flag).trans h
  · have h : b.program.values x b.flag =
        decide (read a.program v.s x < read a.program v.r x) := borrow_lt _ _ _ _ _ v'.z
    rw [v'.left,v'.right] at h
    exact ((keepC.trans keepE (step _ _)).use (by omega) x b.flag).trans h

def batch (f : ℕ → Args d (n+k)) : Arithmetic.Batch (Field d) n k where
  endAt _ := cost d
  ge _ _ := by unfold cost; omega
  make i {_} h Q := run Q ((f i).move h)
  keeps i {_} h Q := kept _ _

theorem batch_size (f : ℕ → Args d (n+k)) (m : ℕ) :
    (batch f).size m ≤ k+m*(20*d) :=
  Batch.size_le (batch f) fun _ _ j => by change cost d j ≤ _; unfold cost; omega

end Fourier.Staircase.Cauchy.Cuts.Rung
