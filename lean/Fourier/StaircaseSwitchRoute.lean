import Fourier.StaircaseSwitchBody
import Fourier.StaircaseReduction

/-!
# One recursive permutation step on coherent Young registers

The two sets of controls only need to contain the right switch bits on
the support of the input. The four child actions preserve this support.
Their product and the two physical banks implement the interval action.
-/

noncomputable section
namespace Fourier.Staircase.Switch.Bank
open CliffordT Young

variable {a b N r : ℕ} (fit : a+b ≤ N) (lo hi : Fin b → Fin r)
    (g : Bits r → GroupN b)

/-- A list of physical switches for one side of the bisection. -/
def layer (fit : a+b ≤ N) (ref : Fin b → Fin r) := bank a fit ref (b/2)

theorem layer_size : (layer fit lo).length = b/2 := size fit lo _ le_rfl

def requested (x : Bits r) := Benes.put a fit (g x)
def collect (fit : a+b ≤ N) (_ : Bits r) := Benes.put a fit (Benes.gather b)
def disperse (fit : a+b ≤ N) (_ : Bits r) := (Benes.put a fit (Benes.gather b))⁻¹

def upper (x : Bits r) := Benes.put a (by omega : a+(b+1)/2 ≤ N) (Benes.upperChild (g x))
def lower (x : Bits r) :=
  Benes.put (a+(b+1)/2) (by omega : a+(b+1)/2+b/2 ≤ N) (Benes.lowerChild (g x))

def Ready (v : Values r N) : Prop :=
  ∀ x μ, v x μ ≠ 0 → x ∘ lo = Benes.input (g x) ∧ x ∘ hi = Benes.output (g x)

theorem route (v : Values r N) (ready : Ready lo hi g v) :
    act (product (layer fit hi)) (act (requested fit g) v) =
    act (disperse fit) (act (lower fit g) (act (upper fit g)
      (act (collect fit) (act (product (layer fit lo)) v)))) := by
  simp only [← act_mul]
  funext x μ
  by_cases zero : v x μ = 0
  · funext T
    simp [act,Young.Cut.Panel.acts,zero]
  obtain ⟨i,o⟩ := ready x μ zero
  have h := congrArg (Benes.put a fit) (Benes.route (g x))
  simp only [map_mul,map_inv,Benes.bottom,Benes.top,Benes.put_put] at h
  simp only [act,layer,perm,i,o,requested,collect,disperse,upper,lower]
  rw [← inv_mul_eq_iff_eq_mul.mp h]
  rfl

end Fourier.Staircase.Switch.Bank
