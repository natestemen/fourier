import Fourier.StaircaseExchangeOperands

/-!
# One job on the current signed copies

Mixed jobs invoke the exterior ribbon program. A same-sign job
dispatches once at the two actual lengths. It may use the full block
capacities of the primary exchange. Only the two exceptional jobs need
the same-sign implementation.
-/

noncomputable section
namespace Fourier.Staircase.Exchange
open Secondary Young Contents Carrier.Circuit Strip
open Young.Cut.Panel (Plan)
open Primary (Chain)

variable {N v j z : ℕ} {P : Plan N} {B : Shape N}

/-- A same-sign implementation needs to work on each indicated signed
subspace, with arbitrary spectators in the orthogonal multiplicity. -/
abbrev Tie (B : Shape N) := Plan N → List ℕ → List ℕ → Orientation →
  (Tableau B → ℂ) → Tableau B → ℂ

def ImplementsTie (B : Shape N) (cap : ℕ) (K : Tie B) : Prop :=
  ∀ (Q : Plan N) (xs ys : List ℕ) (d : Orientation),
    Q.x + Q.y ≤ cap → xs.sum = Q.x → ys.sum = Q.y →
    ∀ u, Chain (young B) d u Q.a (xs ++ ys) Q.c → K Q xs ys d u = young B Q.perm u

def Needs (B : Shape N) (cap : ℕ) (K : Tie B) (js : List Job) : Prop :=
  ∀ t ∈ js, t.virtual → ImplementsTie B cap K

def noTie (B : Shape N) : Tie B := fun _ _ _ _ u => u

theorem no_need {js : List Job} (h : exceptions js = []) (B : Shape N) (cap : ℕ) :
    Needs B cap (noTie B) js := by
  intro t ht eq
  exact False.elim ((List.filter_eq_nil_iff.mp h t ht) eq)

namespace Job

variable {A : Shapes P v j} {K : Tie B} {t : Job} {r : List Slot} {u : Tableau B → ℂ}

instance (t : Job) (A : Shapes P v j) : Decidable (t.Fits A) := by
  unfold Fits; infer_instance

def apply (B : Shape N) (K : Tie B) (t : Job) (A : Shapes P v j) (z : ℕ)
    (u : Tableau B → ℂ) :=
  if h : t.Fits A then
    if t.virtual then
      K (t.plan A h) (word A z t.left t.xs) (word A z t.right t.ys) (Seeds.orient t.left) u
    else (t.operands A z).physical B (t.base A) u
  else u

theorem sizes (h : t.Fits A) :
    (t.plan A h).x = width (volume A) t.xs ∧ (t.plan A h).y = width (volume A) t.ys := by
  simp [plan,Benes.panelPlan,Plan.x,Plan.y,← Nat.add_assoc]

theorem apply_exact (nd : (t.input r).Nodup)
    (fit : P.a + width (volume A) (t.input r) ≤ N)
    (budget : width (volume A) (t.input r) ≤ v*j)
    (need : t.virtual → ImplementsTie B (v*j) K)
    (a : Ready (young B) t A z u) :
    apply B K t A z u = young B (run N (volume A) P.a t.moves).perm u := by
  have f := fits fit
  rw [apply,dif_pos f,← plan_perm nd f]
  split
  next eq =>
    obtain ⟨x,y⟩ := sizes f
    have e : t.left = t.right := beq_iff_eq.mp eq
    simp only [input,width_append] at budget
    refine need eq _ _ _ _ (by omega)
      (a.sums.1.trans x.symm) (a.sums.2.trans y.symm) u ?_
    have tail := a.second
    rw [← e] at tail ⊢
    simpa only [plan,Benes.panelPlan,← Nat.add_assoc] using a.first.append tail
  next ne =>
    have opp : (t.operands A z).sign false ≠ (t.operands A z).sign true := by
      unfold virtual at ne
      simp only [operands,Bool.false_eq_true,if_false,if_true]
      cases h : t.left <;> cases k : t.right <;> simp [h,k,Seeds.orient] at ne ⊢
    rw [Primary.Pair.physical_exact _ _ (operands_fit f a.sums.1 a.sums.2) opp a.signed,
      a.pair_perm f]

end Job
end Fourier.Staircase.Exchange
