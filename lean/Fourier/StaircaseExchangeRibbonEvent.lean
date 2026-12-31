import Fourier.StaircaseExchangeRibbonLoader

/-!
# A chronological ordinary event, including inactive headers

The only conditions concerning the numerical transform are the
actual thin ribbon and degree conditions. The arithmetic obligations
are ordinary basis relabelings and two integer parities.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Contents Exterior Exterior.Batch FiniteExterior Staircase.Cauchy DiagramWindow.Ribbon

variable {t : ℕ}

inductive Encounter (a : Plan) (A B : Signed (dualSize a+t)) (tag : Bits t) :
    State (dualSize a+t) → State (dualSize a+t) → Prop
  | vertical {m k h v N : ℕ} {K : Shape m} {E : Shape (m+k+h)}
      (H : Ribbon a K E v N) (x : Space (Source .horizontal K E))
      {l : Source .horizontal K E → Bits (dualSize a+t)}
      {r : Target .horizontal K E → Bits (dualSize a+t)}
      (test : H.sourceTest A tag false l) (out : H.targetTest B tag false r) :
      Encounter a A B tag (sampled l x) (sampled r ((matrix .horizontal K E).toEuclideanLin x))
  | horizontal {m k h v N : ℕ} {K : Shape m} {E : Shape (m+k+h)}
      (H : Ribbon a K E v N) (y : Space (Target .horizontal K E))
      {l : Target .horizontal K E → Bits (dualSize a+t)}
      {r : Source .horizontal K E → Bits (dualSize a+t)}
      (test : H.targetTest A tag true l) (out : H.sourceTest B tag true r) :
      Encounter a A B tag (sampled l y) (sampled r ((matrix .horizontal K E)ᴴ.toEuclideanLin y))
  | idle (z : ℂ) {l r : Bits (dualSize a+t)}
      (input : A.Computes l (Fin.append (twin a) tag) 0)
      (output : B.Computes r (Fin.append (twin a) tag) 0) :
      Encounter a A B tag (z • ket l) (z • ket r)

namespace Encounter
variable {a : Plan} {A B : Signed (dualSize a+t)} {tag : Bits t}
    {x y : State (dualSize a+t)} (L : Synthesis.Routine)

theorem meeting (e : Encounter a A B tag x y) :
    ∃ u v, Meeting L a u v ∧
      eval A.program x = Control.embed tag (dualSize a) u ∧
      eval B.program y = Control.embed tag (dualSize a) v := by
  cases e with
  | vertical H x test out =>
    exact ⟨_,_,.vertical H x,H.source_read L A tag test x,H.target_read L B tag out _⟩
  | horizontal H y test out =>
    exact ⟨_,_,.horizontal H y,H.target_read L A tag test y,H.source_read L B tag out _⟩
  | idle z input output =>
    exact ⟨_,_,.idle z,read_idle L A tag _ input z,read_idle L B tag _ output z⟩

variable {ι : Type} [Fintype ι] (tags : ι ↪ Bits t)

theorem simultaneous (G : Circuit (dualSize a)) (δ : ℝ) (nn : 0 ≤ δ)
    (acts : ∀ {u v}, Meeting L a u v → dist (eval G u) v ≤ δ*‖u‖) (l r : ι → State (dualSize a+t))
    (e : ∀ i, Encounter a A B (tags i) (l i) (r i)) :
    dist (eval (framed t G A.program B.program)
      (∑ i, l i)) (∑ i, r i) ≤ δ*‖∑ i, l i‖ := by
  choose u v step first last using fun i => meeting L (e i)
  have left : eval A.program (∑ i, l i) = pack tags u := by
    rw [map_sum];exact Finset.sum_congr rfl fun i _ => first i
  have right : eval B.program (∑ i, r i) = pack tags v := by
    rw [map_sum];exact Finset.sum_congr rfl fun i _ => last i
  have unit : ‖pack tags u‖ = ‖∑ i, l i‖ := by rw [← left,LinearIsometryEquiv.norm_map]
  have approx := frame_error (before := A.program) (after := B.program)
    (δ := δ) (ε := 0) (v := ∑ i, r i) tags u v
    nn (fun i => acts (step i)) unit
    (by rw [left,dist_self,zero_mul]) (by rw [right,dist_self,zero_mul])
  simpa only [zero_add,add_zero] using approx

end Encounter
end Fourier.Staircase.Exchange.Hardware
