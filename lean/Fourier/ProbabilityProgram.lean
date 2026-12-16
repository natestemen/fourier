import Fourier.CordicDefaults

/-!
# The complete Boolean probability-angle program

The two inputs use 2j bits (zero padding is allowed). For g = b+u+1
fractional bits, the program computes the difference, two scaled roots,
r vectoring steps, a clipped nearest index and the endpoint defaults.
Everything is appended to the incoming tape. The specification has no
range or sign decisions about the computed trajectory as hypotheses.
-/

namespace Fourier.CliffordT.Boolean.Arithmetic.Cordic
open Signed Compare

def rawSize (k j g r : ℕ) :=
  quantEnd (size (pairSize k j g) (j+g+4) (g+2) r) g

theorem raw_ge (k j g r : ℕ) : k ≤ rawSize k j g r :=
  ((pair_ge k j g).trans (size_ge _ _ _ _)).trans (quant_ge _ _)

def rawPrice (j g r : ℕ) :=
  84*(j+g)^2 + 88*(j+g) + r*lineCost (j+g+4) (g+2) + 84*(g+3)

def rawSpec (b u : ℕ) (c : ℕ → ℕ) (r A D : ℕ) : ℕ :=
  index b u (run (start (b+u+1) A D) (fun d => (c d:ℤ)) r).a

variable {n k j : ℕ} (p : Program n k) (z one enable : Fin (n+k))
  (A B : Word (2*j) (n+k)) (b u : ℕ) (c : ℕ → ℕ) (r : ℕ)

def raw : Bundle n (rawSize k j (b+u+1) r) (b+1) :=
  let g := b+u+1
  let s := vectors p z one A B g c r
  let h := (pair_ge k j g).trans (size_ge _ (j+g+4) (g+2) r)
  quantize s.tape (lift h z) (lift h one) b u s.a

theorem raw_keeps : Keeps p (raw p z one A B b u c r).program :=
  (vectors_keeps _ _ _ _ _ _ _ _).trans (quantize_keeps _ _ _ _ _ _)
    ((pair_ge _ _ _).trans (size_ge _ _ _ _))

theorem raw_cost :
    (raw p z one A B b u c r).program.cost = p.cost + rawPrice j (b+u+1) r := by
  unfold raw
  dsimp only
  erw [quantize_cost,vectors_cost]
  unfold rawPrice
  omega

variable (x : Bits n) (h0 : p.values x z = false) (h1 : p.values x one = true)
  (hr : (r:ℤ) ≤ 2^(b+u+1)) (hc : Envelope (b+u+1) c)

include h0 h1 hr hc in
theorem raw_correct :
    (raw p z one A B b u c r).number x =
      rawSpec b u c r (read p A x) (read p B x) := by
  let g := b+u+1
  let s := vectors p z one A B g c r
  let h := (pair_ge k j g).trans (size_ge _ (j+g+4) (g+2) r)
  have keep : Keeps p s.tape := vectors_keeps _ _ _ _ _ _ _ _
  have e := quantize_correct s.tape (lift h z) (lift h one) b u s.a x
    ((keep.use h x z).trans h0) ((keep.use h x one).trans h1)
  exact e.trans (congrArg (fun v : Point => index b u v.a)
    (vectors_correct p z one A B g x h0 h1 c r hr hc))

def probSize (k j b g r : ℕ) := endSize (rawSize (k+5*(2*j)) j g r) (2*j) b

def work (j b g r : ℕ) :=
  30*j + 16*(j+g)^2 + 18*(j+g) + r*length (j+g+4) (g+2) + 16*(g+3) + 9*(b+1)

theorem prob_size (k j b g r : ℕ) : probSize k j b g r = k + work j b g r := by
  unfold probSize endSize condEnd rawSize quantEnd clipEnd smallEnd work
  rw [size_exact,pair_size]
  omega

theorem prob_ge (k j b g r : ℕ) : k ≤ probSize k j b g r := by rw [prob_size]; omega

def price (j b g r : ℕ) := 138*j + rawPrice j g r + 57*(b+1)

/-- The integer specification used even for zero or invalid denominators. -/
def spec (b u : ℕ) (c : ℕ → ℕ) (r : ℕ) (en : Bool) (A B : ℕ) : ℕ :=
  resolved b en A B (rawSpec b u c r A (B-A))

def interior : Bundle n (rawSize (k+5*(2*j)) j (b+u+1) r) (b+1) :=
  let d := ripple true p z (2*j) B A
  let h := Nat.le_add_right k (5*(2*j))
  raw d.program (lift h z) (lift h one) (lift h ∘ A) d.digits b u c r

def prob : Bundle n (probSize k j b (b+u+1) r) (b+1) :=
  let t := interior p z one A B b u c r
  let h := (Nat.le_add_right k (5*(2*j))).trans (raw_ge _ j (b+u+1) r)
  defaults t.program (lift h z) (lift h one) (lift h enable) (lift h ∘ A) (lift h ∘ B) t.digits

theorem interior_keeps : Keeps p (interior p z one A B b u c r).program :=
  (ripple_keeps _ _ _ _ _).trans (raw_keeps _ _ _ _ _ _ _ _ _) (Nat.le_add_right _ _)

theorem prob_keeps : Keeps p (prob p z one enable A B b u c r).program :=
  (interior_keeps _ _ _ _ _ _ _ _ _).trans (defaults_keeps _ _ _ _ _ _ _)
    ((Nat.le_add_right _ _).trans (raw_ge _ _ _ _))

theorem prob_cost :
    (prob p z one enable A B b u c r).program.cost = p.cost + price j b (b+u+1) r := by
  unfold prob interior
  dsimp only
  erw [defaults_cost,raw_cost,ripple_cost]
  unfold price
  omega

include h0 h1 hr hc in
theorem interior_correct (valid : read p A x < read p B x) :
    (interior p z one A B b u c r).number x =
      rawSpec b u c r (read p A x) (read p B x - read p A x) := by
  let d := ripple true p z (2*j) B A
  let h := Nat.le_add_right k (5*(2*j))
  have keep : Keeps p d.program := ripple_keeps _ _ _ _ _
  have hflag : d.program.values x d.flag = false :=
    Bool.eq_false_iff.mpr (mt (borrow_zero p z B A x h0).mp valid.le.not_gt)
  have eq : read p B x + 2^(2*j) * (d.program.values x d.flag).toNat =
      read d.program d.digits x + read p A x + (p.values x z).toNat := ripple_sub p z B A x
  rw [hflag,h0] at eq
  have hd : read d.program d.digits x = read p B x - read p A x := by simp at eq; omega
  have e := raw_correct d.program (lift h z) (lift h one) (lift h ∘ A) d.digits b u c r x
    ((keep.use h x z).trans h0) ((keep.use h x one).trans h1) hr hc
  rw [keep.read,hd] at e
  exact e

include h0 h1 hr hc in
theorem prob_correct :
    (prob p z one enable A B b u c r).number x =
      spec b u c r (p.values x enable) (read p A x) (read p B x) := by
  let t := interior p z one A B b u c r
  let h := (Nat.le_add_right k (5*(2*j))).trans (raw_ge _ j (b+u+1) r)
  have keep : Keeps p t.program := interior_keeps _ _ _ _ _ _ _ _ _
  have e := defaults_correct t.program (lift h z) (lift h one) (lift h enable)
    (lift h ∘ A) (lift h ∘ B) t.digits x ((keep.use h x z).trans h0) ((keep.use h x one).trans h1)
  rw [keep.read,keep.read,keep.use] at e
  refine e.trans ?_
  by_cases valid : read p A x < read p B x
  · have eq : read t.program t.digits x = _ :=
      interior_correct p z one A B b u c r x h0 h1 hr hc valid
    rw [eq]
    rfl
  · simp only [spec,resolved,if_neg valid]

def compiledOracle {n k w : ℕ} (t : Bundle n k w) : Circuit (n+k+w) :=
  Reversible.lower (t.program.oracle le_rfl t.digits)

theorem compiledOracle_basis {n k w : ℕ} (t : Bundle n k w) (v : Bits n) (y : Bits w) :
    eval (compiledOracle t) (EuclideanSpace.basisFun _ ℂ (layout k v y)) =
      EuclideanSpace.basisFun _ ℂ (layout k v (t.program.addAnswer t.digits v y)) :=
  Program.oracle_basis t.program le_rfl t.digits v y

def probCircuit : Circuit (n+probSize k j b (b+u+1) r+(b+1)) :=
  compiledOracle (prob p z one enable A B b u c r)

theorem prob_gates :
    (probCircuit p z one enable A B b u c r).length =
      2*(p.cost + price j b (b+u+1) r)+(b+1) := by
  unfold probCircuit compiledOracle
  erw [Program.oracle_gates,prob_cost]

def CleanOracle {n k w : ℕ} (t : Bundle n k w) (gs : Circuit (n+k+w)) : Prop :=
  ∀ (v : Bits n) (y : Bits w),
    eval gs (EuclideanSpace.basisFun _ ℂ (layout k v y)) =
      EuclideanSpace.basisFun _ ℂ (layout k v (t.program.addAnswer t.digits v y))

theorem compiledOracle_clean {n k w : ℕ} (t : Bundle n k w) :
    CleanOracle t (compiledOracle t) := compiledOracle_basis t

theorem prob_basis :
    CleanOracle (prob p z one enable A B b u c r) (probCircuit p z one enable A B b u c r) :=
  compiledOracle_clean _

end Fourier.CliffordT.Boolean.Arithmetic.Cordic
