import Fourier.FrontierExpansion

/-!
# Ordered placement along the actual path

An ambient ket is indexed by the physical cut and by the independent
row orders. A single encoding works on every seam, including the turn
from the last row of one column to the first row of the next. The
factorizations before and after each gate are consequences of the
geometric bijections and of the signed strip amplitudes.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge DiagramWindow Exterior

variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r q k : ℕ} {c : Cell}
  {E : Type*} [AddCommGroup E] [Module ℂ E]

/-- Raw ordered basis records. Only the physical cut and the row orders
are supplied to the ambient ket, never a choice of the neighboring gate. -/
abbrev Kets (g : Geometry) (r : ℕ) (E : Type*) :=
  ∀ (a : Frontier) (cs : List Cell), g.Cut a cs → g.Orders r → E

variable (ket : g.Kets r E)

def encode : Encoding g.basis E := fun a cs => {
  toFun x := ∑ X, ∑ ω, ((coeff X ω : ℂ) * x X) • ket a cs X ω
  map_add' := by
    intro x y
    simp only [Pi.add_apply, mul_add, add_smul, Finset.sum_add_distrib]
  map_smul' := by
    intro t x
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.smul_sum,
      smul_smul, mul_left_comm] }

variable (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k)

def enter : ((physicalTile z).Words → ℂ) →ₗ[ℂ] E where
  toFun w := ∑ P, ∑ ω, ((outsideCoeff z ω : ℂ) * w (sourceWord z P ω)) •
    ket a (c :: cs) (before step opp fresh z P) ω
  map_add' := by
    intro x y
    simp only [Pi.add_apply, mul_add, add_smul, Finset.sum_add_distrib]
  map_smul' := by
    intro t x
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.smul_sum,
      smul_smul, mul_left_comm]

def exitWords : ((physicalTile z).Words → ℂ) →ₗ[ℂ] E where
  toFun w := ∑ Q, ∑ ω, ((outsideCoeff z ω : ℂ) * w (targetWord z Q ω)) •
    ket b cs (after step opp fresh z Q) ω
  map_add' := by
    intro x y
    simp only [Pi.add_apply, mul_add, add_smul, Finset.sum_add_distrib]
  map_smul' := by
    intro t x
    simp only [Pi.smul_apply, smul_eq_mul, RingHom.id_apply, Finset.smul_sum,
      smul_smul, mul_left_comm]

def enterEquiv : (Σ z : g.ActiveSector a c cs k, (physicalTile z).Source) ≃ g.Cut a (c :: cs) :=
  (swap step opp fresh).incoming

def exitEquiv : (Σ z : g.ActiveSector a c cs k, (physicalTile z).Target) ≃ g.Cut b cs :=
  (swap step opp fresh).outgoing

theorem encode_before [Fintype (g.ActiveSector a c cs k)] (x : g.Cut a (c :: cs) → ℂ) :
    encode ket a (c :: cs) x = ∑ z : g.ActiveSector a c cs k,
      enter ket step opp fresh z ((physicalTile z).prepare *ᵥ
        fun P => x (before step opp fresh z P)) := by
  change (∑ X, ∑ ω, ((coeff X ω : ℂ) * x X) • ket a (c :: cs) X ω) = _
  rw [← Equiv.sum_comp (enterEquiv step opp fresh) (fun X => ∑ ω, ((coeff X ω : ℂ) * x X) • ket a (c :: cs) X ω),
    Fintype.sum_sigma]
  apply Finset.sum_congr rfl
  intro z _
  simp only [enter, LinearMap.coe_mk, AddHom.coe_mk]
  apply Finset.sum_congr rfl
  intro P _
  apply Finset.sum_congr rfl
  intro ω _
  rw [prepare_weight step opp fresh]
  rfl

theorem encode_after [Fintype (g.ActiveSector a c cs k)] (y : g.Cut b cs → ℂ) :
    encode ket b cs y = ∑ z : g.ActiveSector a c cs k,
      exitWords ket step opp fresh z ((physicalTile z).expand *ᵥ
        fun Q => y (after step opp fresh z Q)) := by
  change (∑ X, ∑ ω, ((coeff X ω : ℂ) * y X) • ket b cs X ω) = _
  rw [← Equiv.sum_comp (exitEquiv step opp fresh) (fun X => ∑ ω, ((coeff X ω : ℂ) * y X) • ket b cs X ω),
    Fintype.sum_sigma]
  apply Finset.sum_congr rfl
  intro z _
  simp only [exitWords, LinearMap.coe_mk, AddHom.coe_mk]
  apply Finset.sum_congr rfl
  intro Q _
  apply Finset.sum_congr rfl
  intro ω _
  rw [expand_weight step opp fresh]
  rfl


/-- A local equation on one raw word. No determinant or signed input
preparation occurs in this condition. -/
def WordAction (op : E →ₗ[ℂ] E) : Prop :=
  ∀ w : (physicalTile z).Words,
    op (enter ket step opp fresh z (Pi.single w 1)) =
      exitWords ket step opp fresh z ((physicalTile z).ordered *ᵥ Pi.single w 1)

variable {ket} {step : SwapAt c a b k}
  {opp : g.sign (row c.1) = dualSign (g.sign (col c.2))} {fresh : c ∉ cs}
  {z : g.ActiveSector a c cs k} {op : E →ₗ[ℂ] E}

theorem WordAction.linear (action : WordAction ket step opp fresh z op)
    (w : (physicalTile z).Words → ℂ) :
    op (enter ket step opp fresh z w) =
      exitWords ket step opp fresh z ((physicalTile z).ordered *ᵥ w) := by
  have eq : w = ∑ j, w j • (Pi.single j 1 : (physicalTile z).Words → ℂ) := by
    ext j
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [eq]
  conv_rhs => rw [eq]
  simp only [map_sum,map_smul,Matrix.mulVec_sum,Matrix.mulVec_smul]
  exact Finset.sum_congr rfl fun i _ => congrArg (w i • ·) (action i)

def placement [Fintype (g.ActiveSector a c cs k)]
    (action : ∀ z : g.ActiveSector a c cs k, WordAction ket step opp fresh z op) :
    (swap step opp fresh).Placement (encode ket a (c :: cs)) (encode ket b cs) op where
  finite := inferInstanceAs (Fintype (g.ActiveSector a c cs k))
  enter := enter ket step opp fresh
  exit := exitWords ket step opp fresh
  before := encode_before ket step opp fresh
  after := encode_after ket step opp fresh
  action z w := (action z).linear w

variable (signs : g.Opposite r q) (ket : g.Kets r E) (ops : Cell → E →ₗ[ℂ] E)

def Actions : Prop :=
  ∀ {a b c cs} (ready : Ready r q a (c :: cs)) (adj : Adjacent r c a b)
    (z : g.ActiveSector a c cs (vertex r c - 1)),
    WordAction ket (ready.swapAt adj) (signs _ ready.fresh.1 _ ready.fresh.2.1)
      ready.fresh.2.2 z (ops c)

def placements (act : Actions signs ket ops) : Placements (splits signs) (encode ket) ops := by
  intro a b c cs ready adj
  letI : Fintype (g.ActiveSector a c cs (vertex r c - 1)) := sectorFintype signs ready adj
  exact placement (act ready adj)

/-- The actual physical rectangle follows by composing the ordered-cell
actions. The same ket is used at a seam regardless of which gate touches
that seam. -/
theorem ordered_rectangle (act : Actions signs ket ops)
    (x : g.Cut (initial r q) (cells r q) → ℂ) :
    run ops (cells r q) (encode ket (initial r q) (cells r q) x) =
      encode ket (finalPath r q) [] (rectangle signs x) :=
  signed_rectangle (splits signs) (placements signs ket ops act) x

end Fourier.RectangleSchedule.Geometry
