import Fourier.FrontierNorm

/-!
# The full ordered Young calculation on geometric rectangles

Each record stores a valid cut and the physical insertion orders.
A local entry is computed by the actual one-letter Young events. The
newly observed row order determines the active output permutation.
Sum over just the active input permutation and lower shape, keeping
the exterior records and future positions fixed. This is a projected
calculation on ordered coordinates. Its action on the signed subspace
is an isometry, without assumptions on an ambient extension.
-/

noncomputable section
open scoped Classical Matrix ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow

variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r q k : ℕ} {c : Cell}

abbrev Ordered (g : Geometry) (r : ℕ) : Bases := fun a cs => g.Cut a cs × g.Orders r

/-- The normalized signed subspace of the complete order register. -/
def chart (r : ℕ) : (g.Cut a cs → ℂ) →ₗ[ℂ] (g.Ordered r a cs → ℂ) where
  toFun x u := (coeff u.1 u.2 : ℂ) * x u.1
  map_add' x y := by funext u; simp [mul_add]
  map_smul' t x := by funext u; simp [mul_left_comm]

theorem chart_isometry (ready : Ready r q a cs) (x y : g.Cut a cs → ℂ) :
    (∑ u, conj (chart r x u) * chart r y u) = ∑ X, conj (x X) * y X := by
  rw [Fintype.sum_prod_type]
  apply Finset.sum_congr rfl
  intro X _
  calc
    _ = ∑ ω : g.Orders r, ((coeff X ω ^ 2 : ℝ) : ℂ) * (conj (x X) * y X) := by
      apply Finset.sum_congr rfl
      intro ω _
      change conj ((coeff X ω : ℂ) * x X) * ((coeff X ω : ℂ) * y X) = _
      rw [map_mul,Complex.conj_ofReal,Complex.ofReal_pow]
      ring
    _ = _ := by rw [← Finset.sum_mul,← Complex.ofReal_sum,coeff_norm ready,Complex.ofReal_one,one_mul]

variable (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k) (hi : c.1 < r)

/-- The local input table bit and middle vertex are recovered from P.
The summation does not erase the permutation of any other row. -/
def evaluate (x : g.Ordered r a (c :: cs) → ℂ) (Q : (physicalTile z).Target)
    (ω : g.Orders r) : ℂ :=
  ∑ P : (physicalTile z).Source, ∑ σ : LocalPerm z,
    eventEntry z.property Q (perm z ω) P σ *
      x (before step opp fresh z P, replaceOrder z hi ω σ)

theorem evaluate_chart (x : g.Cut a (c :: cs) → ℂ) (Q : (physicalTile z).Target)
    (ω : g.Orders r) :
    evaluate step opp fresh z hi (chart r x) Q ω =
      chart r ((swap step opp fresh).layer x) (after step opp fresh z Q,ω) := by
  change _ = (coeff (after step opp fresh z Q) ω : ℂ) *
    (swap step opp fresh).layer x (after step opp fresh z Q)
  have lay : (swap step opp fresh).layer x (after step opp fresh z Q) =
      ∑ P, (physicalTile z).compressed Q P * x (before step opp fresh z P) :=
    (swap step opp fresh).layer_at x z Q
  rw [evaluate, lay, Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro P _
  let h := g.rowSize c z.val.bits
  let p := (nodes z.property).table.normalized.cols P
  let e := eventEntry (h := h) z.property Q (perm z ω) P
  let u := dualSign (g.sign (col c.2))
  calc
    _ = (∑ σ : LocalPerm z, e σ * (oldCoeff u p σ : ℂ)) *
        ((outsideCoeff z ω : ℂ) * x (before step opp fresh z P)) := by
      rw [Finset.sum_mul]
      apply Finset.sum_congr rfl
      intro σ _
      change e σ * ((coeff (before step opp fresh z P) (replaceOrder z hi ω σ) : ℂ) *
        x (before step opp fresh z P)) = _
      rw [before_weight,replace_outside z hi step,replace_perm,Complex.ofReal_mul]
      dsimp only [u,p]
      ring
    _ = _ := by
      have entry : (∑ σ : LocalPerm z, e σ * (oldCoeff u p σ : ℂ)) =
          (u.coeff ((nodes z.property).table.normalized.rows Q) (perm z ω) : ℂ) *
            (physicalTile z).compressed Q P := event_sum z.property Q (perm z ω) P
      rw [entry,after_weight,Complex.ofReal_mul]
      unfold u
      ring


private theorem evaluate_add (x y : g.Ordered r a (c :: cs) → ℂ)
    (Q : (physicalTile z).Target) (ω : g.Orders r) :
    evaluate step opp fresh z hi (x+y) Q ω =
      evaluate step opp fresh z hi x Q ω + evaluate step opp fresh z hi y Q ω := by
  simp only [evaluate,Pi.add_apply,mul_add,Finset.sum_add_distrib]

private theorem evaluate_smul (t : ℂ) (x : g.Ordered r a (c :: cs) → ℂ)
    (Q : (physicalTile z).Target) (ω : g.Orders r) :
    evaluate step opp fresh z hi (t • x) Q ω = t * evaluate step opp fresh z hi x Q ω := by
  simp only [evaluate,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro P _
  exact Finset.sum_congr rfl fun σ _ => mul_left_comm _ _ _

def orderGate : (g.Ordered r a (c :: cs) → ℂ) →ₗ[ℂ] (g.Ordered r b cs → ℂ) where
  toFun x v :=
    let q := (exitEquiv step opp fresh).symm v.1
    evaluate step opp fresh q.1 hi x q.2 v.2
  map_add' := by
    intro x y
    funext v
    let q := (exitEquiv step opp fresh).symm v.1
    exact evaluate_add step opp fresh q.1 hi x y q.2 v.2
  map_smul' := by
    intro t x
    funext v
    let q := (exitEquiv step opp fresh).symm v.1
    exact evaluate_smul step opp fresh q.1 hi t x q.2 v.2

theorem orderGate_at (x : g.Ordered r a (c :: cs) → ℂ)
    (Q : (physicalTile z).Target) (ω : g.Orders r) :
    orderGate step opp fresh hi x (after step opp fresh z Q,ω) =
      evaluate step opp fresh z hi x Q ω := by
  let d := exitEquiv step opp fresh
  exact congrArg (fun q : Σ z : g.ActiveSector a c cs k, (physicalTile z).Target =>
    evaluate step opp fresh q.1 hi x q.2 ω) (d.symm_apply_apply ⟨z,Q⟩)

theorem orderGate_chart (x : g.Cut a (c :: cs) → ℂ) :
    orderGate step opp fresh hi (chart r x) = chart r ((swap step opp fresh).layer x) := by
  funext ⟨Y,ω⟩
  obtain ⟨⟨z,Q⟩,rfl⟩ := (exitEquiv step opp fresh).surjective Y
  exact (orderGate_at step opp fresh z hi (chart r x) Q ω).trans
    (evaluate_chart step opp fresh z hi x Q ω)

variable (signs : g.Opposite r q)

def orderLayer (signs : g.Opposite r q) : Layer r q (g.Ordered r) :=
  fun av adj => orderGate (av.swapAt adj) (signs _ av.fresh.1 _ av.fresh.2.1)
    av.fresh.2.2 av.fresh.1

theorem path_chart (p : Path r q a cs b) (x : g.Cut a cs → ℂ) :
    p.product (orderLayer signs) (chart r x) =
      chart r (p.product (compressed (splits signs)) x) := by
  induction p with
  | nil => rfl
  | cons av adj tail ih =>
    rw [Path.product, Path.product, LinearMap.comp_apply, LinearMap.comp_apply]
    unfold orderLayer
    rw [orderGate_chart]
    exact ih _

/-- A complete ordered sweep agrees on the entire signed subspace with
the geometric minor circuit. There is no local operator hypothesis. -/
theorem full_ordered (x : g.Cut (initial r q) (cells r q) → ℂ) :
    (schedule r q).product (orderLayer signs) (chart r x) =
      chart r (rectangle signs x) :=
  path_chart signs (schedule r q) x

theorem ordered_isometry (x y : g.Cut (initial r q) (cells r q) → ℂ) :
    (∑ t, conj ((schedule r q).product (orderLayer signs) (chart r x) t) *
      (schedule r q).product (orderLayer signs) (chart r y) t) =
    ∑ u, conj (chart r x u) * chart r y u := by
  have final : Ready r q (finalPath r q) [] := ⟨cells r q, (List.append_nil _).symm, traverse r q⟩
  rw [full_ordered,full_ordered,chart_isometry final,chart_isometry (ready_initial r q),
    rectangle_unitary]

/-- At empty exterior endpoints, the starting labels are precisely
tables of bits with the specified margins and the final labels are
the pair of signed chains. No input path or output orders are assumed. -/
theorem closed_ordered (l : g.left = ⊥) (u : g.right = ⊥) (x : g.Table r q → ℂ) :
    (schedule r q).product (orderLayer signs)
        (chart r (x ∘ tableEquiv l u r q)) =
      chart r (closedRectangle signs l u x ∘ chainsEquiv g r q) := by
  rw [full_ordered]
  congr 1
  funext X
  change rectangle signs (x ∘ tableEquiv l u r q) X =
    rectangle signs (x ∘ tableEquiv l u r q)
      ((chainsEquiv g r q).symm (chainsEquiv g r q X))
  rw [Equiv.symm_apply_apply]

end Fourier.RectangleSchedule.Geometry
