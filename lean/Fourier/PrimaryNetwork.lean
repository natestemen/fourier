import Fourier.PrimaryLocal
import Fourier.PrimaryLeaf
import Fourier.PrimaryScales
import Fourier.BenesSchedule

/-!
# Realizing the panel gates of both bisections

The base branch uses a public adjacent word. Longer calls use both
levels of saved carriers and the rounded virtual chain. The adjoint
of a clean return to blank is the adjoint of its blank-to-blank
block, with the list of children read in reverse.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Primary
open Young Young.Cut Young.Cut.Panel Contents Benes Carrier.Circuit
variable {N a x y n : ℕ} {B : Shape N}
set_option exponentiation.threshold 8192

def adjoint {X : Type} [Fintype X] (D : (X → ℂ) → X → ℂ) (v : X → ℂ) (T : X) :=
  ∑ S, conj (D (ket T) S) * v S

theorem adjoint_exact {D : (Tableau B → ℂ) → Tableau B → ℂ} {p : GroupN N}
    (h : ∀ v, D v = young B p v) (v : Tableau B → ℂ) :
    adjoint D v = young B p⁻¹ v := by
  funext T
  change _ = acts B p⁻¹ v T
  simp only [adjoint,h,young_basis,Complex.conj_ofReal,acts,(representation _).inv,
    Matrix.transpose_apply]

def realizePanel (B : Shape N) (fit : a+(x+y) ≤ N) :=
  if h : Deep (x+y) N then
    applyLocal B (panelPlan a x y fit) (x+y) (cutWidth (x+y) N) (steps (x+y) N) h.steps_pos
  else (basePanel a x y fit).young B

theorem realizePanel_exact (fit : a+(x+y) ≤ N) (v : Tableau B → ℂ) :
    realizePanel B fit v = young B (Benes.put a fit (Young.Cut.exchange x y)) v := by
  rw [realizePanel]
  split
  next h =>
    have size : (panelPlan a x y fit).x + (panelPlan a x y fit).y ≤ x+y := by
      simp only [panelPlan,Plan.x,Plan.y]
      omega
    rw [applyLocal_exact h.schedule size h.cut_pos,panelPlan_perm]
  next =>
    rw [Program.young_eq,basePanel_perm]
    rfl

def panelChildren (N b : ℕ) (back : Bool) :=
  let fs := if Deep b N then calls b (cutWidth b N) else []
  if back then fs.reverse else fs

theorem panelChildren_order (N b : ℕ) (back : Bool) :
    Children ⟨.panel,b⟩ (panelChildren N b back) := by
  cases back <;> simp only [panelChildren,Bool.false_eq_true,if_false,if_true]
  · split
    next h => exact (public_order h.1 _).1
    next => exact .leaf _
  · split
    next h => exact (public_order h.1 _).2
    next => exact .leaf _

def realizeGate (B : Shape N) : Gate N → (Tableau B → ℂ) → Tableau B → ℂ
  | .adjacent s => (Gate.adjacent s).young B
  | .panel _ _ _ fit back =>
      if back then adjoint (realizePanel B fit) else realizePanel B fit

theorem realizeGate_exact (g : Gate N) (v : Tableau B → ℂ) :
    realizeGate B g v = g.young B v := by
  cases g with
  | adjacent => rfl
  | panel a x y fit back =>
    rw [Gate.young_eq,realizeGate,Gate.perm]
    split
    · exact adjoint_exact (realizePanel_exact fit) v
    · exact realizePanel_exact fit v

def realize (B : Shape N) : Program N → (Tableau B → ℂ) → Tableau B → ℂ
  | .empty => id
  | .gate e => realizeGate B e
  | .seq p q => realize B q ∘ realize B p
  | .call _ p => realize B p

theorem realize_exact (p : Program N) (v : Tableau B → ℂ) :
    realize B p v = p.young B v := by
  induction p generalizing v with
  | empty => rfl
  | gate => exact realizeGate_exact _ _
  | seq p q f g => rw [realize,Function.comp_apply,g,f];rfl
  | call f p ih => exact ih v

def route (B : Shape N) (fit : a+n ≤ N) (p : GroupN n) :=
  realize B (actionAt a fit p)

theorem route_exact (fit : a+n ≤ N) (p : GroupN n) (v : Tableau B → ℂ) :
    route B fit p v = young B (Benes.put a fit p) v := by
  rw [route,realize_exact,action_young]
  rfl

theorem route_full (p : GroupN N) (v : Tableau B → ℂ) :
    route B (by omega : 0+N ≤ N) p v = young B p v := by
  rw [route_exact,put_full]

theorem route_clean (fit : a+n ≤ N) (f : GroupN n → Tableau B → ℂ) :
    (fun p => realize B (actionAt a fit p).adj (route B fit p (f p))) = f := by
  funext p
  rw [realize_exact,route,realize_exact,Program.cancel]

end Fourier.Primary
