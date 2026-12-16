import Fourier.FrontierOrderSplit

/-!
# A local signed-column criterion for the full ordered rectangle

At a fixed exterior record, vary only the active permutation of one
row. A local signed operator equation on this smaller set of words
suffices for the global seam. It need not hold on the complement of
the signed input columns or on words with repeated labels.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Exterior

variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r q k : ℕ} {c : Cell}
  {E : Type*} [AddCommGroup E] [Module ℂ E]
  (ket : g.Kets r E) (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k) (hi : c.1 < r)

def basisVector (X : g.Cut a cs) : E := ∑ ω, (coeff X ω : ℂ) • ket a cs X ω

theorem encode_sum (x : g.Cut a cs → ℂ) :
    encode ket a cs x = ∑ X, x X • basisVector ket X := by
  simp only [encode,LinearMap.coe_mk,AddHom.coe_mk,basisVector,Finset.smul_sum,
    smul_smul,mul_comm]

def lowerVector (ω : g.Orders r) (P : (physicalTile z).Source) : E :=
  ∑ σ : LocalPerm z, (oldCoeff (dualSign (g.sign (col c.2)))
    ((nodes z.property).table.normalized.cols P) σ : ℂ) •
      ket a (c :: cs) (before step opp fresh z P) (replaceOrder z hi ω σ)

def upperVector (ω : g.Orders r) (Q : (physicalTile z).Target) : E :=
  ∑ τ : LocalPerm z, ((dualSign (g.sign (col c.2))).coeff
    ((nodes z.property).table.normalized.rows Q) τ : ℂ) •
      ket b cs (after step opp fresh z Q) (replaceOrder z hi ω τ)

theorem mean_before (P : (physicalTile z).Source) :
    Fintype.card (LocalPerm z) • basisVector ket (before step opp fresh z P) =
      ∑ ω, (outsideCoeff z ω : ℂ) • lowerVector ket step opp fresh z hi ω P := by
  rw [basisVector,← exchange_sum z hi]
  apply Finset.sum_congr rfl
  intro ω _
  rw [lowerVector,Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro σ _
  rw [before_weight, replace_outside z hi step, replace_perm, Complex.ofReal_mul, smul_smul]

theorem mean_after (Q : (physicalTile z).Target) :
    Fintype.card (LocalPerm z) • basisVector ket (after step opp fresh z Q) =
      ∑ ω, (outsideCoeff z ω : ℂ) • upperVector ket step opp fresh z hi ω Q := by
  rw [basisVector,← exchange_sum z hi]
  apply Finset.sum_congr rfl
  intro ω _
  rw [upperVector,Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro τ _
  rw [after_weight, replace_outside z hi step, replace_perm, Complex.ofReal_mul, smul_smul]

/-- Single-cell interface for an ambient ordered calculation. The
external row orders and future hit positions can be fixed arbitrarily. -/
def SignedColumn (op : E →ₗ[ℂ] E) : Prop :=
  ∀ (ω : g.Orders r) (P : (physicalTile z).Source),
    op (lowerVector ket step opp fresh z hi ω P) =
      ∑ Q, (physicalTile z).compressed Q P • upperVector ket step opp fresh z hi ω Q

variable {ket} {step : SwapAt c a b k}
  {opp : g.sign (row c.1) = dualSign (g.sign (col c.2))} {fresh : c ∉ cs}
  {z : g.ActiveSector a c cs k} {hi : c.1 < r} {op : E →ₗ[ℂ] E}

theorem SignedColumn.on_cut (act : SignedColumn ket step opp fresh z hi op)
    (P : (physicalTile z).Source) :
    op (basisVector ket (before step opp fresh z P)) =
      ∑ Q, (physicalTile z).compressed Q P • basisVector ket (after step opp fresh z Q) := by
  have nz : (Fintype.card (LocalPerm z) : ℂ) ≠ 0 :=
    Nat.cast_ne_zero.mpr Fintype.card_ne_zero
  apply smul_right_injective E nz
  dsimp only
  rw [Nat.cast_smul_eq_nsmul, Nat.cast_smul_eq_nsmul, ← map_nsmul, mean_before ket step opp fresh z hi]
  rw [map_sum,Finset.smul_sum]
  simp only [map_smul,act _ _,Finset.smul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro Q _
  rw [smul_comm (Fintype.card (LocalPerm z)),mean_after ket step opp fresh z hi,Finset.smul_sum]
  exact Finset.sum_congr rfl fun ω _ => smul_comm _ _ _


theorem seam [Fintype (g.ActiveSector a c cs k)]
    (act : ∀ z : g.ActiveSector a c cs k, SignedColumn ket step opp fresh z hi op)
    (x : g.Cut a (c :: cs) → ℂ) :
    op (encode ket a (c :: cs) x) =
      encode ket b cs ((swap step opp fresh).layer x) := by
  rw [encode_sum,encode_sum]
  rw [← Equiv.sum_comp (enterEquiv step opp fresh) (fun X => x X • basisVector ket X),
    ← Equiv.sum_comp (exitEquiv step opp fresh)
      (fun Y => (swap step opp fresh).layer x Y • basisVector ket Y)]
  rw [Fintype.sum_sigma,Fintype.sum_sigma,map_sum]
  apply Finset.sum_congr rfl
  intro z _
  change op (∑ P, x (before step opp fresh z P) • basisVector ket (before step opp fresh z P)) =
    ∑ Q, (swap step opp fresh).layer x (after step opp fresh z Q) •
      basisVector ket (after step opp fresh z Q)
  rw [map_sum]
  simp only [map_smul,(act z).on_cut,Finset.smul_sum]
  rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro Q _
  have eq : (swap step opp fresh).layer x (after step opp fresh z Q) =
      ∑ P, (physicalTile z).compressed Q P * x (before step opp fresh z P) :=
    (swap step opp fresh).layer_at x z Q
  rw [eq, Finset.sum_smul]
  apply Finset.sum_congr rfl
  intro P _
  rw [smul_smul,mul_comm]

variable (signs : g.Opposite r q) (ket : g.Kets r E) (ops : Cell → E →ₗ[ℂ] E)

/-- Only the one signed column test for an individual physical crossing
remains to be discharged by the ambient representation. -/
def SignedActions : Prop :=
  ∀ {a b c cs} (ready : Ready r q a (c :: cs)) (adj : Adjacent r c a b)
    (z : g.ActiveSector a c cs (vertex r c - 1)),
    SignedColumn ket (ready.swapAt adj) (signs _ ready.fresh.1 _ ready.fresh.2.1)
      ready.fresh.2.2 z ready.fresh.1 (ops c)

theorem seam_agreement (act : SignedActions signs ket ops) :
    LocalAgreement (compressed (splits signs)) (encode ket) ops := by
  intro a b c cs ready adj X
  letI : Fintype (g.ActiveSector a c cs (vertex r c - 1)) := sectorFintype signs ready adj
  exact seam (act ready adj) (Pi.single X 1)

theorem from_signed_columns (act : SignedActions signs ket ops)
    (x : g.Cut (initial r q) (cells r q) → ℂ) :
    run ops (cells r q) (encode ket (initial r q) (cells r q) x) =
      encode ket (finalPath r q) [] (rectangle signs x) :=
  LinearMap.congr_fun (RectangleSchedule.rectangle (seam_agreement signs ket ops act)) x

end Fourier.RectangleSchedule.Geometry
