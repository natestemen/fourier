import Fourier.StaircaseStripTable

/-!
# Reading a prefix on the installed mass tape

A sampled bit only depends on bits of higher significance. The left
child additionally fixes the next bit to zero. Both controls ignore
the remaining low bits, including arbitrary data below that bit.
-/

namespace Fourier.Staircase.Peel.Test
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Fmm

variable {n k d : ℕ} (P : Program n k) (z : Fin (n+k)) (u v : Word d (n+k))

def endAt (k d : ℕ) := k+5*d+5*d+2
theorem ge (k d : ℕ) : k ≤ endAt k d := by unfold endAt; omega

def same : Program n (endAt k d) :=
  let f := ripple true P z d u v
  let a := Nat.le_add_right k (5*d)
  let g := ripple true f.program (lift a z) d (lift a ∘ v) (lift a ∘ u)
  let b := Nat.le_add_right (k+5*d) (5*d)
  let r := g.program.snoc (.xor (lift b f.flag) g.flag)
  r.snoc (.neg (Fin.last _))

def flag (n k d : ℕ) : Fin (n+endAt k d) := Fin.last (n+(k+5*d+5*d+1))

theorem keeps : Keeps P (same P z u v) :=
  (((ripple_keeps _ _ _ _ _).trans (ripple_keeps _ _ _ _ _) (Nat.le_add_right k (5*d))).trans
    (keeps_snoc _ _) (by omega)).trans (keeps_snoc _ _) (by omega)

theorem correct (x : Bits n) (hz : P.values x z = false) :
    (same P z u v).values x (flag n k d) = true ↔ P.values x ∘ u = P.values x ∘ v := by
  let f := ripple true P z d u v
  let a := Nat.le_add_right k (5*d)
  let g := ripple true f.program (lift a z) d (lift a ∘ v) (lift a ∘ u)
  let b := Nat.le_add_right (k+5*d) (5*d)
  have keep : Keeps P f.program := ripple_keeps _ _ _ _ _
  have post : Keeps f.program g.program := ripple_keeps _ _ _ _ _
  have lt : f.program.values x f.flag = decide (read P u x < read P v x) :=
    borrow_lt P z u v x hz
  have gt : g.program.values x g.flag = decide (read P v x < read P u x) :=
    (borrow_lt f.program (lift a z) (lift a ∘ v) (lift a ∘ u) x
      ((keep.use a x _).trans hz)).trans (by rw [keep.read,keep.read])
  have out : (same P z u v).values x (flag n k d) =
      !(g.program.values x (lift b f.flag) ^^ g.program.values x g.flag) := by
    let gate := Op.xor (lift b f.flag) g.flag
    refine (Program.values_new (g.program.snoc gate) (.neg (Fin.last _)) x).trans ?_
    exact congrArg (!·) (Program.values_new _ gate x)
  rw [out,post.use,lt,gt,← Digit.value_injective.eq_iff]
  change _ ↔ read P u x = read P v x
  rcases lt_trichotomy (read P u x) (read P v x) with l|e|g
  · simp [l,l.not_gt,l.ne]
  · simp [e]
  · simp [g,g.not_gt,g.ne']

def above {m : ℕ} (z : Fin m) (u : Word d m) (b : ℕ) : Word d m :=
  fun i => if b ≤ i.val then u i else z

theorem at_above (x : Bits n) (hz : P.values x z = false) (b : ℕ) :
    P.values x ∘ above z u b = Rect.high b (P.values x ∘ u) := by
  funext i
  simp only [Function.comp_apply,above,Rect.high]
  split <;> simp [hz]

end Fourier.Staircase.Peel.Test
