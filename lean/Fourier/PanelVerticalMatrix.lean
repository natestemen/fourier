import Fourier.PanelVerticalChain

/-!
# The V/V Young exchange matrix

The coefficient is evaluated between the actual vertical chain
vectors. Its two chain signs are independent and the middle sign
uses the physical lengths of the exchanged lists.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Young.Cut.Panel.Gauge
open Contents TransposeBranch
variable {n d : ℕ} {B : Shape n}

theorem forward_inner (d : ℕ) (B : Shape n) (u v : Tableau (shape B) → ℂ) :
    (∑ S, conj (forward d B u S) * forward d B v S) = ∑ S, conj (u S) * v S := by
  rw [← Equiv.sum_comp (tableaux B) (fun S => conj (u S) * v S)]
  refine Finset.sum_congr rfl fun S _ => ?_
  rw [forward,forward,map_mul,phase_real,mul_mul_mul_comm,phase_mul,one_mul]

theorem acts_scale (p : GroupN n) (z : Tableau B → ℂ) (a : ℂ) :
    acts B p (a • z) = a • acts B p z := by
  funext U
  simp only [acts,Pi.smul_apply,smul_eq_mul,Finset.mul_sum,mul_left_comm a]

theorem overlap (P : Plan n) (lo : d ≤ P.a)
    {u v : Tableau (shape B) → ℂ} {x y : Tableau B → ℂ} {a b : ℂ}
    (hx : forward d B u = a • x) (hy : forward d B v = b • y) :
    (∑ S, conj (v S) * acts (shape B) P.perm u S) =
      conj b * ((-1 : ℂ) ^ (P.x * P.y) * a) *
        ∑ U, conj (y U) * acts B P.perm x U := by
  rw [← forward_inner d B,intertwine (twist_plan B P lo),hy,hx,acts_scale,plan_sign,Finset.mul_sum]
  refine Finset.sum_congr rfl fun S _ => ?_
  simp only [Pi.smul_apply,smul_eq_mul,map_mul]
  ring

end Fourier.Young.Cut.Panel.Gauge

namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Young.TransposeBranch Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (T : Fill h.right)

def chainSign := Gauge.chain x.imageSeries.D r

theorem chainSign_sq : x.chainSign ^ 2 = 1 := Gauge.chain_sq _ _

theorem chainSign_real : conj x.chainSign = x.chainSign := Gauge.chain_real _ _

def exchangeSign (Z : Plan r) : ℂ :=
  let P := x.imageSeries.physical Z
  (-1 : ℂ) ^ (P.x * P.y)

theorem exchangeSign_sq : x.exchangeSign Z ^ 2 = 1 := by
  rw [exchangeSign,← Gauge.plan_sign,sq,Gauge.sign_sq]

def verticalSource : Tableau (shape x.virtualSeries.top) → ℂ :=
  (Gauge.dual g).chainAmp (Gauge.transpose x.imageSeries.D) r
    (Gauge.point (tableaux _ T))

def verticalDestination (y : x.Fixed h) : Tableau (shape x.virtualSeries.top) → ℂ :=
  (Gauge.dual h).chainAmp (Gauge.transpose y.val.imageSeries.D) r
    (Gauge.point (tableaux _ T))

def verticalCoefficient (Z : Plan r) (y : x.Fixed h) :=
  ∑ U, conj (x.verticalDestination T y U) *
    acts (shape x.virtualSeries.top) (x.imageSeries.physical Z).perm (x.verticalSource T) U

variable (right : h.right = g.right)
  (pos : ∀ i < r, g.sign (row i) = .horizontal)
  (pos' : ∀ i < r, h.sign (row i) = .horizontal)

include right pos in
theorem forward_source :
    Gauge.forward h.right.card x.virtualSeries.top (x.verticalSource T) =
      x.chainSign • (x.imageSeries.wave (singleRoot T) : Tableau x.virtualSeries.top → ℂ) := by
  funext U
  exact Gauge.chain_forward T
    (show x.imageSeries.D 0 = h.right from (x.end_shape _ le_rfl).trans right.symm)
    x.same_endpoint.symm x.imageSeries.valid pos U

include pos' in
theorem forward_destination (y : x.Fixed h) :
    Gauge.forward h.right.card x.virtualSeries.top (x.verticalDestination T y) =
      y.val.chainSign • x.destination E T y := by
  funext U
  exact Gauge.chain_forward T
    (show y.val.imageSeries.D 0 = h.right from y.val.end_shape _ le_rfl)
    ((y.property _ le_rfl).symm.trans y.val.same_endpoint.symm) y.val.imageSeries.valid pos' U

include right in
theorem exchange_late : h.right.card ≤ (x.imageSeries.physical Z).a := by
  have e : h.right.card = x.imageSeries.cut 0 :=
    congrArg YoungDiagram.card (right.trans (x.end_shape _ le_rfl).symm)
  exact e.le.trans (x.imageSeries.mono (Nat.zero_le _) (Z.ab.trans (Z.bc.trans Z.fit)))

include right pos pos' in
theorem vertical_matrix (y : x.Fixed h) :
    x.verticalCoefficient T Z y =
      y.val.chainSign * (x.exchangeSign Z * x.chainSign) * x.coefficient E T y := by
  have e := Gauge.overlap (x.imageSeries.physical Z) (x.exchange_late (Z := Z) right)
    (x.forward_source T right pos) (x.forward_destination E T pos' y)
  rw [y.val.chainSign_real] at e
  exact e

end Fourier.RectangleSchedule.Geometry.Seam
