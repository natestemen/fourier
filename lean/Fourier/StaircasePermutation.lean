import Fourier.StaircaseSwitchRoute

/-!
# One level of the physical permutation recursion

The four recursive requests are for gather, the two children and inverse
gather, in that order. A frame gives their actual input and output
boundaries and the two runs of the classical emitter on the intervening
switch programs. The two banks use the same scratch space. Preparing
and subsequently erasing the controls are separate local pieces.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Synthesis Young

variable {a b N r m : ℕ} (n t : ℕ) (K : Routine)
    (fit : a+b ≤ N) (lo hi : Fin b → Fin r) (g : Bits r → GroupN b)

abbrev bankWord := program n t K (layer fit lo)

def bankCost := (bankWord n t K fit lo).length + (bankWord n t K fit hi).length

theorem bankCost_le :
    bankCost n t K fit lo hi ≤ b * ((67000 + K.slotCoefficient) * (sizeBits n+t+4)^5) := by
  apply (Nat.add_le_add (length n t K (layer fit lo)) (length n t K (layer fit hi))).trans
  rw [layer_size,layer_size,← Nat.add_mul]
  exact Nat.mul_le_mul_right _ (by omega)

def first (v : Values r N) := act (product (layer fit lo)) v
def packed (v : Values r N) := act (collect fit) (first fit lo v)
def high (v : Values r N) := act (upper fit g) (packed fit lo v)
def both (v : Values r N) := act (lower fit g) (high fit lo g v)
def unpacked (v : Values r N) := act (disperse fit) (both fit lo g v)

structure Frame (P : Machine.Program) (spec : Requests m (wires n t r N))
    (x y : Point m (wires n t r N)) where
  v : Logical m → Values r N
  ready : ∀ ξ, Ready lo hi g (v ξ)
  u₁ : Point m (wires n t r N)
  u₂ : Point m (wires n t r N)
  u₃ : Point m (wires n t r N)
  u₄ : Point m (wires n t r N)
  u₅ : Point m (wires n t r N)
  input : ∀ ξ, x.view ξ = encode n t (v ξ)
  afterInput : ∀ ξ, u₁.view ξ = encode n t (first fit lo (v ξ))
  afterGather : ∀ ξ, u₂.view ξ = encode n t (packed fit lo (v ξ))
  afterUpper : ∀ ξ, u₃.view ξ = encode n t (high fit lo g (v ξ))
  afterLower : ∀ ξ, u₄.view ξ = encode n t (both fit lo g (v ξ))
  afterInverse : ∀ ξ, u₅.view ξ = encode n t (unpacked fit lo g (v ξ))
  output : ∀ ξ, y.view ξ = encode n t (act (requested fit g) (v ξ))
  costIn : ℕ
  costOut : ℕ
  w₁ : ℕ
  w₂ : ℕ
  w₃ : ℕ
  w₄ : ℕ
  beginRun : Machine.Run P x.pc u₁.pc ((bankWord n t K fit lo).map Machine.token) costIn
  gather : spec ⟨.gather,b,N⟩ u₁ u₂ w₁
  top : spec ⟨.perm,(b+1)/2,N⟩ u₂ u₃ w₂
  bottom : spec ⟨.perm,b/2,N⟩ u₃ u₄ w₃
  inverseGather : spec ⟨.gather,b,N⟩ u₄ u₅ w₄
  endRun : Machine.Run P u₅.pc y.pc
    ((reverse (bankWord n t K fit hi)).map Machine.token) costOut

variable {n K fit lo hi g} {p R : ℕ} {P : Machine.Program}
    {spec : Requests m (wires n (localBits m p R) r N)}
    {x y : Point m (wires n (localBits m p R) r N)}
    (f : Frame n (localBits m p R) K fit lo hi g P spec x y)

def Frame.peak := max f.w₁ (max f.w₂ (max f.w₃ f.w₄))

theorem Frame.body (cap : N ≤ n) :
    Body P spec p R x y (permList b N) (bankCost n (localBits m p R) K fit lo hi)
      (f.costIn + f.costOut) (b/2 + b/2) f.peak := by
  have left : Images n (localBits m p R) (layer fit lo) x f.u₁ :=
    ⟨f.v, f.input, f.afterInput⟩
  have right : Images n (localBits m p R) (layer fit hi) y f.u₅ := by
    refine ⟨fun ξ => act (requested fit g) (f.v ξ),f.output,?_⟩
    intro ξ
    rw [route fit lo hi g _ (f.ready ξ)]
    exact f.afterInverse ξ
  have endBank := uncompute n K _ cap right f.endRun (Body.done (P := P)
    (spec := spec) (p := p) (r := R) y)
  have middle := Body.invoke f.gather (Body.invoke f.top
    (Body.invoke f.bottom (Body.invoke f.inverseGather endBank)))
  have result := piece n K _ cap left f.beginRun middle
  simp only [Nat.add_zero,Nat.max_zero,layer_size] at result
  exact result

end Fourier.Staircase.Switch.Bank
