import Fourier.RibbonGaps

/-!
# The geometrical ordinary-column minor

With no star, the row and column words coincide with the two vertical
strip words. The sign is a product of strict comparisons in those
words. The squared magnitude uses just the two full spectator lists.
-/

noncomputable section
open scoped Classical
namespace Fourier.DiagramWindow.Ribbon
open Exterior Triangular Finset Young.StripSeed

def pairs (Q P : Finset ℕ) (F : ℕ → ℕ → ℝ) := ∏ i ∈ Q, ∏ j ∈ P, F i j

def comparison (K B : YoungDiagram) (i j : ℕ) : ℝ :=
  if (high B i : ℝ) - 1 < (low K j : ℝ) then -1 else 1

def separation (K B : YoungDiagram) (i j : ℕ) : ℝ :=
  distance (high B i) (low K j)

def fullPhase (h : ℕ) (K R S B : YoungDiagram) : ℝ :=
  (-1 : ℝ) ^ h.choose 2 * pairs (active S B) (active K R) (comparison K B)

def spectator (K R S B : YoungDiagram) (N : ℕ) (z : ℝ) :=
  leftList K R N (distance z) / rightList B S N (distance z)

def fullMagnitude (K R S B : YoungDiagram) (N : ℕ) :=
  (∏ i ∈ active S B, spectator K R S B N ((high B i : ℝ)-1)) *
    ∏ j ∈ active K R, (spectator K R S B N (low K j))⁻¹

variable {K R S B : YoungDiagram} {h : ℕ}
  (v : Valid .vertical K R) (w : Valid .horizontal K S)
  (a : Valid .horizontal R B) (b : Valid .vertical S B)
  (len : R.card = K.card + h) (out : B.card = S.card + h)

private theorem comparisons :
    (-1 : ℝ) ^ h.choose 2 * comparePhase (b.labels out) (v.labels len) =
      fullPhase h K R S B := by
  unfold comparePhase fullPhase pairs comparison
  rw [high_product b out (fun z => ∏ j, if z < v.labels len j then (-1 : ℝ) else 1)]
  congr 1
  refine prod_congr rfl fun i _ => ?_
  exact low_product v len (fun z => if (high B i : ℝ) - 1 < z then -1 else 1)

include v w a b len out in
private theorem identify (c : Compatible R S)
    (P : (nodes c).table.normalized.In h) (Q : (nodes c).table.normalized.Out h)
    (ep : (incoming c h P).val = K) (eq : (outgoing c h Q).val = B)
    (hp : (nodes c).table.normalized.cols P = some ∘ v.labels len)
    (hq : (nodes c).table.normalized.rows Q = b.labels out) :
    let z := (nodes c).table.normalized.block h Q P
    z = ((fullPhase h K R S B * |z.re| : ℝ) : ℂ) ∧
      z ^ 2 = (fullMagnitude K R S B (R.card + S.card) : ℂ) := by
  let d := (nodes c).table.normalized
  let g := (nodes c).interlaced.normalizedBoundary.boundary
  let u := (nodes c).interlaced.normalizedBoundary.residues (fun _ _ => rfl) (fun _ _ => rfl)
  have iq : StrictMono (d.rows Q) := hq.symm ▸ b.sorted out
  have aux (z : ℝ) : ratio d Q P (distance z) = spectator K R S B (R.card+S.card) z :=
    complement_ratio c P Q v w a b ep eq (distance z) fun t => (distance_pos z t).ne'
  constructor
  · have s := d.block_sign g u Q P _ hp iq (v.sorted len)
    rw [show d.rows Q = _ from hq,comparisons] at s
    exact s
  · refine (d.block_magnitude g u Q P _ hp).trans ?_
    simp only [row_ratio d g Q P,col_ratio d g Q P _ hp,aux,
      show d.rows Q = _ from hq,fullMagnitude]
    rw [high_product b out (spectator K R S B (R.card+S.card)),
      low_product v len (fun z => (spectator K R S B (R.card+S.card) z)⁻¹)]

include v w a b len out in
theorem ordinary :
    let z := OpenCell.coefficient .horizontal h K R S B
    z = ((fullPhase h K R S B * |z.re| : ℝ) : ℂ) ∧
      z ^ 2 = (fullMagnitude K R S B (R.card + S.card) : ℂ) := by
  let L : SignedValley .horizontal R S h := ⟨K,v,w,Or.inl len⟩
  let U : SignedPeak .horizontal R S h := ⟨B,a,b,out⟩
  let c := signed_valley L
  let P := (signedIncoming c h).symm L
  let Q := (signedOutgoing c h).symm U
  have ep : InputStrip.lower c P = K := congrArg Subtype.val ((signedIncoming c h).apply_symm_apply L)
  have eq : (OutputStrip.target c Q).val = B :=
    congrArg Subtype.val ((signedOutgoing c h).apply_symm_apply U)
  have hp : (nodes c).table.normalized.cols P = some ∘ v.labels len := by
    have l : R.card = (InputStrip.lower c P).card + h := by rw [ep,len]
    rw [InputStrip.ordinary c P l]
    congr 1
    exact (show ∀ (D : YoungDiagram) (u : Valid .vertical D R) (e : R.card = D.card+h),
      D = K → u.labels e = v.labels len from fun D _ _ hh => by subst D; rfl) _ _ _ ep
  have hq : (nodes c).table.normalized.rows Q = b.labels out := by
    rw [← OutputStrip.labels c Q]
    exact (show ∀ (D : YoungDiagram) (u : Valid .vertical S D) (e : D.card = S.card+h),
      D = B → u.labels e = b.labels out from fun D _ _ hh => by subst D; rfl) _ _ _ eq
  have cell : OpenCell.coefficient .horizontal h K R S B =
      (nodes c).table.normalized.block h Q P := OpenCell.coefficient_valley L U
  rw [cell]
  exact identify v w a b len out c P Q ep eq hp hq

end Fourier.DiagramWindow.Ribbon
