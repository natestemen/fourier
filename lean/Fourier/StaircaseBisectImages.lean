import Fourier.StaircaseBisectBudget

/-!
# Constructing the intermediate quantum images

Only the two outer images are given. At an internal boundary use the
exact unitary of an adjacent decomposition to construct an isometry on
the original input space. This decomposition is for the proof alone.
Only a small frame or a direct exchange emits its expanded word.
-/

noncomputable section
namespace Fourier.Staircase.Bisection
open CliffordT Young Switch.Bank Synthesis

variable {m n p r N a b : ℕ}

def Tree.expanded : Tree r N → List (Link r N)
  | .bank ls => ls
  | .panel c d x y fit back => links c (.panel d x y fit back)
  | .seq l t => l.expanded ++ t.expanded
  | .frame _ t => t.expanded

theorem Tree.expanded_eq (t : Tree r N) : product t.expanded = t.perm := by
  induction t with
  | seq l t hl ht =>
    funext u
    rw [expanded,product_append,hl,ht]
    rfl
  | frame c t ih => exact ih
  | _ => rfl

abbrev width (n m p r N : ℕ) := wires n (precision m p) r N
abbrev Boundary (n m p r N : ℕ) := Point m (width n m p r N)

def Arrives (t : Tree r N) (A B : Boundary n m p r N) : Prop :=
  ∃ v : Logical m → Values r N,
    (∀ ξ, A.view ξ = encode n (precision m p) (v ξ)) ∧
    (∀ ξ, B.view ξ = encode n (precision m p) (act t.perm (v ξ)))

variable {A B : Boundary n m p r N}

theorem Arrives.bank {ls : List (Link r N)} (h : Arrives (.bank ls) A B) :
    Nonempty (Images n (precision m p) ls A B) := by
  obtain ⟨v,i,o⟩ := h
  exact ⟨v,i,o⟩

theorem Arrives.split (K : Routine) (cap : N ≤ n) {l t : Tree r N}
    (h : Arrives (.seq l t) A B) (pc : Machine.Config) :
    ∃ X : Boundary n m p r N, X.pc = pc ∧ Arrives l A X ∧ Arrives t X B := by
  obtain ⟨v,i,o⟩ := h
  let U := target n (precision m p) l.expanded
  let X : Boundary n m p r N := ⟨pc, U.toLinearIsometry.comp A.view⟩
  have middle (ξ) : X.view ξ = encode n (precision m p) (act l.perm (v ξ)) := by
    change U (A.view ξ) = _
    rw [i]
    unfold U
    rw [target_eq n _ K _ cap,l.expanded_eq]
  refine ⟨X,rfl,⟨v,i,middle⟩,fun ξ => act l.perm (v ξ),middle,?_⟩
  intro ξ
  rw [o,← act_mul]; rfl

theorem Arrives.panel {c : Fin r} {d x y : ℕ} {fit : d+(x+y) ≤ N} {back : Bool}
    (h : Arrives (.panel c d x y fit back) A B) :
    if back then Switch.Bank.PanelImage c fit B A else Switch.Bank.PanelImage c fit A B := by
  obtain ⟨v,i,o⟩ := h
  have forward : product (direct c d x y fit) = Switch.Bank.panel c fit :=
    funext fun u => direct_eq c u fit
  cases back
  · simp only [Tree.perm,links,Bool.false_eq_true,if_false,forward] at o
    exact ⟨v,i,o⟩
  · let f := (Tree.panel c d x y fit true).perm
    refine ⟨fun ξ => act f (v ξ),o,?_⟩
    intro ξ
    have cancel : (fun u => Switch.Bank.panel c fit u * f u) = fun _ => 1 := by
      funext u
      simp [f,Tree.perm,links,product_rev,forward]
    rw [i,← act_mul,cancel,act_id]

/-- The controlling register can be in superposition. The promise on
the tape is needed only at an occupied control and shape. -/
def Prepared (ref : ℕ → Fin r) (fit : a+b ≤ N) (g : Bits r → GroupN b)
    (A B : Boundary n m p r N) : Prop :=
  ∃ v : Logical m → Values r N,
    (∀ ξ, A.view ξ = encode n (precision m p) (v ξ)) ∧
    (∀ ξ, B.view ξ = encode n (precision m p) (act (requested fit g) (v ξ))) ∧
    ∀ ξ u μ, v ξ u μ ≠ 0 → Loaded u ref (settings (Benes.actionAt a fit (g u)))

theorem Prepared.arrives {ref : ℕ → Fin r} {fit : a+b ≤ N} {g : Bits r → GroupN b}
    (h : Prepared ref fit g A B) : Arrives (actionTree ref fit) A B := by
  obtain ⟨v,i,o,ready⟩ := h
  refine ⟨v,i,?_⟩
  intro ξ
  rw [o]
  congr 1
  funext u μ
  by_cases zero : v ξ u μ = 0
  · funext T
    simp [act,Young.Cut.Panel.acts,zero]
  have h := action u ref fit (g u) (ready ξ u μ zero)
  simp only [act,actionTree,h,requested]

end Fourier.Staircase.Bisection
