import Fourier.PrimaryHorizontal
import Fourier.PanelTwist

/-!
# Vertical exchange on an arbitrary signed sector

The gauge is needed only on the suffix starting at the two words.
The scalar of the stable exchange is paid separately, once.
-/

noncomputable section
namespace Fourier.Primary
open Young Young.Cut.Panel Contents Carrier.Circuit Layout Secondary Strip
open TransposeBranch Equiv
variable {N n a c d l b : ℕ} {xs ys : List ℕ} {B : Shape N} {u : Tableau B → ℂ}

theorem conjugate (p : GroupN N) (twist : Gauge.Twist d B p)
    (v : Tableau (TransposeBranch.shape B) → ℂ) :
    Gauge.forward d B (young (TransposeBranch.shape B) p v) =
      Gauge.sign p • young B p (Gauge.forward d B v) :=
  Gauge.intertwine twist v

theorem on_vertical (lo : d ≤ a) (h : SignedAt (young B) a n .vertical u) :
    SignedAt (young (TransposeBranch.shape B)) a n .horizontal (Gauge.backward d B u) := by
  obtain ⟨fit,sig⟩ := h
  refine ⟨fit,fun g => ?_⟩
  let I := StripSeed.band a N n fit
  have phase : Gauge.sign (Benes.put a fit g) = (Orientation.vertical.character g : ℂ) := by
    have e : Perm.sign (Benes.put a fit g) = Perm.sign g :=
      Perm.sign_extendDomain _ (Equiv.ofInjective I.slot I.inj)
    simp [Gauge.sign,e,Orientation.character]
  have twist : Gauge.Twist d B (Benes.put a fit g) :=
    Gauge.twist_interval B I g fun i => lo.trans (Nat.le_add_right _ i.val)
  have inj : Function.Injective (Gauge.forward d B) :=
    Function.LeftInverse.injective (g := Gauge.backward d B) (fun _ => Gauge.backward_forward _)
  simp only [show Orientation.horizontal.character g = 1 from rfl,Complex.ofReal_one,one_smul]
  apply inj
  rw [conjugate _ twist,Gauge.forward_backward,sig,← phase,smul_smul,Gauge.sign_sq,one_smul]

theorem Chain.transpose (lo : d ≤ a) (h : Chain (young B) .vertical u a xs c) :
    Chain (young (TransposeBranch.shape B)) .horizontal (Gauge.backward d B u) a xs c := by
  induction h with
  | nil => exact .nil _
  | cons head _ ih => exact .cons (on_vertical lo head) (ih (lo.trans (Nat.le_add_right _ _)))

def vv (B : Shape N) (P : Plan N) (xs ys : List ℕ) (b l : ℕ) (pos : 0 < l)
    (u : Tableau B → ℂ) : Tableau B → ℂ :=
  (-1 : ℂ) ^ (P.x * P.y) • Gauge.forward P.a B
    (hh (TransposeBranch.shape B) P xs ys b l pos (Gauge.backward P.a B u))

theorem vv_exact (B : Shape N) (P : Plan N) (pos : 0 < l) (sch : Schedule b)
    (x : P.x ≤ w b) (y : P.y ≤ w b) (hx : xs.sum = P.x) (hy : ys.sum = P.y)
    {u : Tableau B → ℂ} (h : Chain (young B) .vertical u P.a (xs ++ ys) P.c) :
    vv B P xs ys b l pos u = young B P.perm u := by
  rw [vv,hh_exact _ _ pos sch x y hx hy (h.transpose le_rfl),
    conjugate _ (Gauge.twist_plan B P le_rfl),Gauge.forward_backward,← Gauge.plan_sign,
    smul_smul,Gauge.sign_sq,one_smul]

end Fourier.Primary
