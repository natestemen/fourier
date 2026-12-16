import Fourier.BooleanSigned

/-!
# An executable vectoring CORDIC tape

One stage reads the sign of the original y, then performs three signed
updates. Both shifts refer to the input coordinates of that stage. The
third operand is an arbitrary word of public coefficients or precomputed
values. Shift amounts never incur gates. The correctness theorem records
exactly where signed range checks are needed.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Signed

structure Point where
  x : ℤ
  y : ℤ
  a : ℤ
  deriving DecidableEq, Repr

/-- The executable integer specification, including the tie at y = 0. -/
def advance (v : Point) (d : ℕ) (c : ℤ) : Point :=
  if v.y < 0 then ⟨v.x - v.y / 2^d, v.y + v.x / 2^d, v.a - c⟩
  else ⟨v.x + v.y / 2^d, v.y - v.x / 2^d, v.a + c⟩

def run (v : Point) (c : ℕ → ℤ) : ℕ → Point
  | 0 => v
  | d+1 => advance (run v c d) d (c d)

def Safe (w t : ℕ) (v : Point) : Prop := Fits w v.x ∧ Fits w v.y ∧ Fits t v.a

structure Registers (n k w t : ℕ) where
  tape : Program n k
  x : Word (w+1) (n+k)
  y : Word (w+1) (n+k)
  a : Word (t+1) (n+k)

variable {n k w t : ℕ}

def Registers.point (s : Registers n k w t) (v : Bits n) : Point :=
  ⟨get s.tape s.x v,get s.tape s.y v,get s.tape s.a v⟩

def lineCost (w t : ℕ) := 50*(w+1)+25*(t+1)+2
def length (w t : ℕ) := 12*(w+1)+6*(t+1)+1

def first (k w : ℕ) := endpoint k (w+1)
def second (k w : ℕ) := endpoint (first k w+1) (w+1)
def after (k w t : ℕ) := endpoint (second k w) (t+1)

theorem after_eq (k w t : ℕ) : after k w t = k + length w t := by
  unfold after second first endpoint length
  omega

theorem first_ge (k w : ℕ) : k ≤ first k w := endpoint_ge _ _
theorem second_ge (k w : ℕ) : first k w+1 ≤ second k w := endpoint_ge _ _
theorem after_ge (k w t : ℕ) : second k w ≤ after k w t := endpoint_ge _ _

variable (s : Registers n k w t) (d : ℕ) (c : Word (t+1) (n+k))

def flag := s.y (Fin.last w)

def xUpdate : Result n (first k w) (w+1) :=
  update s.tape (flag s) s.x (right s.y d)

def negated : Program n (first k w+1) :=
  (xUpdate s d).program.snoc (.neg (lift (first_ge k w) (flag s)))

def yUpdate : Result n (second k w) (w+1) :=
  let h := (first_ge k w).trans (Nat.le_succ _)
  update (negated s d) (Fin.last (n+first k w))
    (lift h ∘ s.y) (lift h ∘ right s.x d)

def aUpdate : Result n (after k w t) (t+1) :=
  let h := ((first_ge k w).trans (Nat.le_succ _)).trans (second_ge k w)
  update (yUpdate s d).program (lift h (flag s)) (lift h ∘ s.a) (lift h ∘ c)

def stage : Registers n (after k w t) w t :=
  let h := after_ge k w t
  let g := ((Nat.le_succ _).trans (second_ge k w)).trans h
  ⟨(aUpdate s d c).program,lift g ∘ (xUpdate s d).digits,
    lift h ∘ (yUpdate s d).digits,(aUpdate s d c).digits⟩

theorem stage_cost : (stage s d c).tape.cost = s.tape.cost + lineCost w t := by
  unfold stage aUpdate yUpdate negated xUpdate
  dsimp only
  erw [update_cost,update_cost,Program.cost,update_cost]
  simp only [Op.cost,lineCost]
  omega

theorem x_keeps : Keeps s.tape (xUpdate s d).program := update_keeps _ _ _ _
theorem neg_keeps : Keeps s.tape (negated s d) :=
  (x_keeps s d).trans (keeps_snoc _ _) (first_ge k w)
theorem y_keeps : Keeps s.tape (yUpdate s d).program :=
  (neg_keeps s d).trans (update_keeps _ _ _ _) ((first_ge k w).trans (Nat.le_succ _))
theorem stage_keeps : Keeps s.tape (stage s d c).tape :=
  (y_keeps s d).trans (update_keeps _ _ _ _)
    (((first_ge k w).trans (Nat.le_succ _)).trans (second_ge k w))

private theorem stage_point (v : Bits n) :
    (stage s d c).point v =
      ⟨resultValue (xUpdate s d) v, resultValue (yUpdate s d) v, resultValue (aUpdate s d c) v⟩ := by
  have ka : Keeps (yUpdate s d).program (aUpdate s d c).program := update_keeps _ _ _ _
  have ky : Keeps (negated s d) (yUpdate s d).program := update_keeps _ _ _ _
  have kx : Keeps (xUpdate s d).program (aUpdate s d c).program :=
    ((keeps_snoc _ _).trans ky (Nat.le_succ _)).trans ka ((Nat.le_succ _).trans (second_ge k w))
  let g := ((Nat.le_succ _).trans (second_ge k w)).trans (after_ge k w t)
  have ex := kept kx g v (xUpdate s d).digits
  have ey := kept ka (after_ge k w t) v (yUpdate s d).digits
  exact congrArg₂ (fun x y => Point.mk x y (resultValue (aUpdate s d c) v)) ex ey

private theorem stage_abstract (v : Bits n) (x y a : ℤ)
    (safe : Safe w t ⟨x,y,a⟩)
    (hx : resultValue (xUpdate s d) v ≡ x [ZMOD 2^(w+1)])
    (hy : resultValue (yUpdate s d) v ≡ y [ZMOD 2^(w+1)])
    (ha : resultValue (aUpdate s d c) v ≡ a [ZMOD 2^(t+1)]) :
    (stage s d c).point v = ⟨x,y,a⟩ := by
  have ex : resultValue (xUpdate s d) v = x := unique (range _) safe.1 hx
  have ey : resultValue (yUpdate s d) v = y := unique (range _) safe.2.1 hy
  have ea : resultValue (aUpdate s d c) v = a := unique (range _) safe.2.2 ha
  rw [stage_point,ex,ey,ea]

theorem stage_correct (v : Bits n)
    (safe : Safe w t (advance (s.point v) d (get s.tape c v))) :
    (stage s d c).point v = advance (s.point v) d (get s.tape c v) := by
  let f := s.tape.values v (flag s)
  have hx := update_mod s.tape (flag s) s.x (right s.y d) v
  rw [Signed.shift] at hx
  let h := (first_ge k w).trans (Nat.le_succ _)
  have hy := update_mod (negated s d) (Fin.last (n+first k w))
    (lift h ∘ s.y) (lift h ∘ right s.x d) v
  have neg : (negated s d).values v (Fin.last (n+first k w)) = !f := by
    rw [negated,Program.values_new,Op.read,(x_keeps s d).use]
  rw [neg,kept (neg_keeps s d),kept (neg_keeps s d),Signed.shift] at hy
  let h' := h.trans (second_ge k w)
  have ha := update_mod (yUpdate s d).program (lift h' (flag s))
    (lift h' ∘ s.a) (lift h' ∘ c) v
  rw [(y_keeps s d).use,kept (y_keeps s d),kept (y_keeps s d)] at ha
  let z := get s.tape c v
  let g := s.point v
  have fs : f = true ↔ g.y < 0 := sign (s.tape.values v ∘ s.y)
  have expr : advance g d z =
      ⟨addOrSub f g.x (g.y / 2^d),addOrSub (!f) g.y (g.x / 2^d),addOrSub f g.a z⟩ := by
    unfold advance
    by_cases hf : f = true
    · rw [if_pos (fs.mp hf),hf]; rfl
    · rw [if_neg (mt fs.mpr hf),Bool.eq_false_iff.mpr hf]; rfl
  rw [expr] at safe ⊢
  exact stage_abstract s d c v _ _ _ safe hx hy ha

/-- The prefix size is public. -/
def size (k w t : ℕ) : ℕ → ℕ
  | 0 => k
  | r+1 => after (size k w t r) w t

theorem size_exact (k w t r : ℕ) : size k w t r = k+r*length w t := by
  induction r with
  | zero => simp [size]
  | succ r ih => rw [size,after_eq,ih,Nat.succ_mul,Nat.add_assoc]

theorem size_ge (k w t r : ℕ) : k ≤ size k w t r := by rw [size_exact]; omega

variable (cs : ℕ → Word (t+1) (n+k))

def build : (r : ℕ) → Registers n (size k w t r) w t
  | 0 => s
  | r+1 => stage (build r) r (lift (size_ge k w t r) ∘ cs r)

theorem build_cost (r : ℕ) :
    (build s cs r).tape.cost = s.tape.cost + r*lineCost w t := by
  induction r with
  | zero => simp [build]; rfl
  | succ r ih =>
    rw [build]
    erw [stage_cost,ih,Nat.succ_mul,Nat.add_assoc]

theorem build_keeps (r : ℕ) : Keeps s.tape (build s cs r).tape := by
  induction r with
  | zero => exact keeps_refl _
  | succ r ih =>
    rw [build]
    exact ih.trans (stage_keeps _ _ _) (size_ge _ _ _ _)

/-- No guessed signs appear in the hypothesis. Range bounds are needed
only for the actual floor-shifted integer trajectory. -/
theorem build_correct (r : ℕ) (v : Bits n)
    (safe : ∀ i, i ≤ r → Safe w t (run (s.point v) (fun l => get s.tape (cs l) v) i)) :
    (build s cs r).point v = run (s.point v) (fun l => get s.tape (cs l) v) r := by
  induction r with
  | zero => rfl
  | succ r ih =>
    have prev := ih (fun i hi => safe i (by omega))
    have now := safe (r+1) le_rfl
    rw [run,← prev] at now
    have coeff := kept (build_keeps s cs r) (size_ge _ _ _ _) v (cs r)
    rw [build,run,← prev]
    have e := stage_correct (build s cs r) r (lift (size_ge k w t r) ∘ cs r) v (by rwa [coeff])
    rw [coeff] at e
    exact e

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
