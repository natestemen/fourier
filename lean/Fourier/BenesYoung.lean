import Fourier.BenesNetwork
import Fourier.PanelImage

/-!
# The ideal Beneš program acts on actual Young tableaux

An enabled switch is the adjacent Young generator, and a panel
is the stable interval exchange in the same Young representation.
Composition implements the requested permutation in either direction.
All coefficients changing a box outside the interval are zero.
-/

noncomputable section
open scoped Classical
namespace Fourier.Benes
open Contents Young Young.Cut Young.Cut.Panel Equiv

variable {N n a x y : ℕ}

def panelPlan (a x y : ℕ) (fit : a+(x+y) ≤ N) : Plan N :=
  ⟨a,a+x,a+(x+y),by omega,by omega,fit⟩

theorem panelPlan_perm (fit : a+(x+y) ≤ N) :
    (panelPlan a x y fit).perm = put a fit (exchange x y) := by
  apply Equiv.ext
  intro i
  apply Fin.ext
  rw [Plan.at_slot,panel_at]
  simp only [panelPlan,Plan.x,Plan.y]
  split_ifs <;> omega

variable {B : Shape N}

theorem identity (z : Tableau B → ℂ) : acts B 1 z = z := by
  funext U
  simp [acts,(representation _).one,Matrix.one_apply,apply_ite Complex.ofReal,ite_mul]

def Gate.young (B : Shape N) (e : Gate N) (z : Tableau B → ℂ) : Tableau B → ℂ :=
  match e with
  | .adjacent s =>
      if s.enabled then fun U => ∑ V, (generator B s.a s.b U V : ℂ) * z V else z
  | .panel a x y fit back =>
      let p := (panelPlan a x y fit).perm
      acts B (if back then p⁻¹ else p) z

theorem Gate.young_eq (e : Gate N) (z : Tableau B → ℂ) :
    e.young B z = acts B e.perm z := by
  cases e with
  | adjacent s =>
    rw [Gate.young,Gate.perm,Switch.perm]
    split
    · funext U
      rw [acts,representation_swap B _ _ s.adj]
    · exact (identity z).symm
  | panel a x y fit back => rw [Gate.young,Gate.perm,panelPlan_perm]

def Program.young (B : Shape N) : Program N → (Tableau B → ℂ) → Tableau B → ℂ
  | .empty, z => z
  | .gate e, z => e.young B z
  | .seq p q, z => q.young B (p.young B z)
  | .call _ p, z => p.young B z

theorem Program.young_eq (p : Program N) (z : Tableau B → ℂ) :
    p.young B z = acts B p.perm z := by
  induction p generalizing z with
  | empty => exact (identity z).symm
  | gate e => exact e.young_eq _
  | seq p q a b => rw [young,perm,b,a,acts_mul]
  | call f p ih => exact ih _

theorem Program.cancel (p : Program N) (z : Tableau B → ℂ) :
    p.adj.young B (p.young B z) = z := by
  rw [young_eq,young_eq,adj_perm,← acts_mul,inv_mul_cancel,identity]

variable (g : GroupN n) (fit : a+n ≤ N)

theorem action_young (z : Tableau B → ℂ) :
    (actionAt a fit g).young B z = acts B (put a fit g) z := by
  rw [Program.young_eq,(action_exact g fit).1]

theorem adjoint_young (z : Tableau B → ℂ) :
    (actionAt a fit g).adj.young B z = acts B (put a fit g⁻¹) z := by
  rw [Program.young_eq,Program.adj_perm,(action_exact g fit).1,map_inv]

theorem full_young {A : Shape n} (z : Tableau A → ℂ) :
    (actionAt 0 (by omega : 0+n ≤ n) g).young A z = acts A g z := by
  rw [action_young,put_full]

theorem gather_young (z : Tableau B → ℂ) :
    (gatherAt a n fit).young B z = acts B (put a fit (gather n)) z := by
  rw [Program.young_eq]
  by_cases pos : 0 < n
  · rw [(gather_realizes fit pos).perm]
  · rw [gatherAt,dif_pos (by omega),Program.perm,leaf_perm fit (by omega)]

theorem exterior (U V : Tableau B) (i : Fin N) (out : i.val < a ∨ a+n ≤ i.val)
    (nz : (representation N).rep B (actionAt a fit g).perm U V ≠ 0) :
    U.box i = V.box i := by
  rw [(action_exact g fit).1] at nz
  refine interval_preserves (Young.StripSeed.band a N n fit) g U V nz i ?_
  intro j e
  have : i.val = a+j.val := congrArg Fin.val e
  omega

def controlled (v : GroupN n → Tableau B → ℂ) (g : GroupN n) :=
  (actionAt a fit g).young B (v g)

theorem controlled_eq (v : GroupN n → Tableau B → ℂ) :
    controlled fit v = fun g => acts B (put a fit g) (v g) :=
  funext fun g => action_young g fit (v g)

theorem controlled_cleanup (v : GroupN n → Tableau B → ℂ) :
    (fun g => (actionAt a fit g).adj.young B (controlled fit v g)) = v :=
  funext fun _ => Program.cancel _ _

end Fourier.Benes
