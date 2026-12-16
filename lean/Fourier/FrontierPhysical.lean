import Fourier.FrontierSeam
import Fourier.PhysicalCell

/-!
# From ordered Young matrix elements to the geometric seam

Compute the cell coefficient by the product of the actual one-letter
Young crossings for each legal order pair. The signed minor identity
sums those entries against the canonical ordered source. Thus a test
on ordered Young elements suffices, with no minor in the hypothesis.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.RectangleSchedule.Geometry
open Edge Equiv DiagramWindow Exterior Triangular Strip Boundary.Nodes.Window
open Contents (Tableau tableau_nonempty)

section Physical
variable {s : Orientation} {R S : YoungDiagram} {h : ℕ}
  (d : Compatible (orient s R) (orient s S))
  (Q : (nodes d).table.normalized.Out h) (τ : Perm (Fin h))
  (P : (nodes d).table.normalized.In h) (σ : Perm (Fin h))

def eventEntry : ℂ :=
  if Legal ((nodes d).table.normalized.rows Q ∘ τ) ∧
      OldLegal ((nodes d).table.normalized.cols P) σ then
    matrixProduct s (prefixes h) Q τ P σ (diagram_padded d)
  else 0

theorem event_sum :
    (∑ σ : Perm (Fin h), eventEntry d Q τ P σ *
      (oldCoeff (dualSign s) ((nodes d).table.normalized.cols P) σ : ℂ)) =
    ((dualSign s).coeff ((nodes d).table.normalized.rows Q) τ : ℂ) *
      (signedTile d h).compressed Q P := by
  by_cases l : Legal ((nodes d).table.normalized.rows Q ∘ τ)
  · obtain ⟨U⟩ := tableau_nonempty (OutputStrip.base S)
    have eq := InputStrip.signed_minor d P Q U τ l (prefixes h)
    rw [InputStrip.targetVector,OutputStrip.coefficient] at eq
    refine Eq.trans ?_ eq
    apply Finset.sum_congr rfl
    intro π _
    rw [eventEntry, if_congr (and_iff_right l) rfl rfl]
    split
    · cases s <;> rfl
    · rw [zero_mul]
  · have sep : Separated ((nodes d).table.normalized.rows Q) := by
      rw [← OutputStrip.labels d Q]
      exact Young.StripSeed.Valid.separated _ _
    have hz := root_zero _ (sep.permute _ τ) l
    have he : (dualSign s).coeff ((nodes d).table.normalized.rows Q) τ = 0 := by
      cases s <;> simp [dualSign,Orientation.coeff,V,H,hz]
    simp [eventEntry,l,he]


/-- The scalar ordered transform is also the contraction of the true
signed induction matrix. The multiplier may be zero. -/
theorem event_transfer {k : ℕ} (len : R.card = (InputStrip.lower d P).card + k)
    (V : Tableau (OutputStrip.base (InputStrip.lower d P)))
    (T : Tableau (OutputStrip.base S)) (p : Young.GroupN S.card)
    (l : Legal ((nodes d).table.normalized.rows Q ∘ τ)) :
    PhysicalStream.transfer d P len V Q p (OutputStrip.extension d Q T τ l) =
      (∑ σ : Perm (Fin h), eventEntry d Q τ P σ *
        (oldCoeff (dualSign s) ((nodes d).table.normalized.cols P) σ : ℂ)) *
      (Young.SignedInduction.entry s V T p : ℂ) := by
  rw [PhysicalStream.cell d P len V Q T p _ (OutputStrip.extension_prefix d Q T τ l),
    InputStrip.targetVector, OutputStrip.coefficient,event_sum]

end Physical


variable {g : Geometry} {a b : Frontier} {cs : List Cell} {r q k : ℕ} {c : Cell}
  {E : Type*} [AddCommGroup E] [Module ℂ E]
  (ket : g.Kets r E) (step : SwapAt c a b k)
  (opp : g.sign (row c.1) = dualSign (g.sign (col c.2))) (fresh : c ∉ cs)
  (z : g.ActiveSector a c cs k) (hi : c.1 < r)

/-- A local matrix-element equation, tested only on the signed source
column, with each future position fixed. There is no exterior transform
on the right side. -/
def PhysicalColumn (op : E →ₗ[ℂ] E) : Prop :=
  ∀ (ω : g.Orders r) (P : (physicalTile z).Source),
    op (lowerVector ket step opp fresh z hi ω P) =
      ∑ Q : (physicalTile z).Target, ∑ τ : LocalPerm z,
        (∑ σ : LocalPerm z, eventEntry z.property Q τ P σ *
          (oldCoeff (dualSign (g.sign (col c.2))) ((nodes z.property).table.normalized.cols P) σ : ℂ)) •
            ket b cs (after step opp fresh z Q) (replaceOrder z hi ω τ)

variable {ket} {step : SwapAt c a b k}
  {opp : g.sign (row c.1) = dualSign (g.sign (col c.2))} {fresh : c ∉ cs}
  {z : g.ActiveSector a c cs k} {hi : c.1 < r} {op : E →ₗ[ℂ] E}

theorem PhysicalColumn.signed (act : PhysicalColumn ket step opp fresh z hi op) :
    SignedColumn ket step opp fresh z hi op := by
  intro ω P
  rw [act ω P]
  apply Finset.sum_congr rfl
  intro Q _
  rw [upperVector, Finset.smul_sum]
  apply Finset.sum_congr rfl
  intro τ _
  rw [smul_smul,mul_comm]
  exact congrArg (fun t : ℂ => t • ket b cs (after step opp fresh z Q) (replaceOrder z hi ω τ))
    (event_sum z.property Q τ P)

variable (signs : g.Opposite r q) (ket : g.Kets r E) (ops : Cell → E →ₗ[ℂ] E)

def PhysicalActions : Prop :=
  ∀ {a b c cs} (ready : Ready r q a (c :: cs)) (adj : Adjacent r c a b)
    (z : g.ActiveSector a c cs (vertex r c - 1)),
    PhysicalColumn ket (ready.swapAt adj) (signs _ ready.fresh.1 _ ready.fresh.2.1)
      ready.fresh.2.2 z ready.fresh.1 (ops c)

theorem from_physical_columns (act : PhysicalActions signs ket ops)
    (x : g.Cut (initial r q) (cells r q) → ℂ) :
    run ops (cells r q) (encode ket (initial r q) (cells r q) x) =
      encode ket (finalPath r q) [] (rectangle signs x) :=
  from_signed_columns signs ket ops (fun av adj z => (act av adj z).signed) x

end Fourier.RectangleSchedule.Geometry
