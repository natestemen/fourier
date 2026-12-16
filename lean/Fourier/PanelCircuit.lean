import Fourier.PanelCoordinates

/-!
# The forward rectangle on the routed compressed register

The routed register is exactly the encoding of a unique input to
the destination rectangle. Its output is the Young exchange in the
normalized strip-chain basis and has zero amplitude off the initial
virtual chain. No assumption about intermediate total shapes is used.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (t : h.Opposite r q) (T : Fill h.right) (w : Root)
    (left : h.left = g.left) (right : h.right = g.right)
    (pos : ∀ i < r, g.sign (row i) = .horizontal)
    (pos' : ∀ i < r, h.sign (row i) = .horizontal)
    (neg : ∀ j < q, g.sign (col j) = .vertical)
    (neg' : ∀ j < q, h.sign (col j) = .vertical)
    (unit : rootDot h.left w w = 1)

include pos' neg' unit in
theorem forward (v : h.OpenInput r q → ℂ) (u : h.Seam r q q) :
    (∑ U, ∑ l, conj (x.frame E t T w u U l) * x.encoded E t T w v U l) =
      rectangle t v (h.lastSeam r q u) := by
  rw [x.encoded_sum]
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  conv_lhs =>
    arg 2
    ext
    rw [Finset.sum_comm]
  rw [Finset.sum_comm]
  have eq (y : h.Seam r q q) :
      (∑ U, ∑ l, conj (x.frame E t T w u U l) *
        (rectangle t v (h.lastSeam r q y) * x.frame E t T w y U l)) =
      rectangle t v (h.lastSeam r q y) * (if u = y then 1 else 0) := by
    rw [← x.frame_inner E t T w pos' neg' unit u y]
    simp only [Finset.mul_sum,mul_left_comm]
  simp_rw [eq]
  simp

include pos' neg' unit in
theorem encoded_injective : Function.Injective (x.encoded E t T w) := by
  intro v a eq
  apply (rectangle t).injective
  funext u
  obtain ⟨y,rfl⟩ := (h.lastSeam r q).surjective u
  rw [← x.forward E t T w pos' neg' unit v y,← x.forward E t T w pos' neg' unit a y,eq]

def output : h.OpenOutput r q → ℂ := fun u =>
  let y := (h.lastSeam r q).symm u
  if same : ∀ j ≤ q, y.shape j = x.shape j then x.coefficient E T ⟨y,same⟩ else 0

theorem output_at (y : h.Seam r q q) :
    x.output E T (h.lastSeam r q y) =
      if same : ∀ j ≤ q, y.shape j = x.shape j then x.coefficient E T ⟨y,same⟩ else 0 := by
  simp [output]

theorem output_encoded :
    x.encoded E t T w ((rectangle t).symm (x.output E T)) =
      ∑ y : x.Fixed h, x.coefficient E T y • x.frame E t T w y.val := by
  rw [x.encoded_sum]
  simp only [LinearEquiv.apply_symm_apply,x.output_at,dite_smul,zero_smul]
  exact (Fintype.sum_subtype_add_sum_subtype
    (fun y : h.Seam r q q => ∀ j ≤ q, y.shape j = x.shape j)
    (fun y => if same : ∀ j ≤ q, y.shape j = x.shape j then
      x.coefficient E T ⟨y,same⟩ • x.frame E t T w y else 0)).symm.trans (by
        refine (congrArg₂ (· + ·) ?_ ?_).trans (add_zero _)
        · exact Finset.sum_congr rfl fun y _ => dif_pos y.property
        · exact Finset.sum_eq_zero fun y _ => dif_neg y.property)

include left right pos pos' neg neg' unit in
theorem circuit (s : g.Opposite r q) (v : h.OpenInput r q → ℂ) :
    let F := x.pendingColors
    let X := x.imageSeries
    x.encoded E t T w v =
      F.central (X.alignment Z).bands (X.order Z)
        (F.compress X.labels (x.inverseState s (singleRoot T) w)) ↔
      rectangle t v = x.output E T := by
  dsimp only
  rw [x.compressed_expansion E T w left right pos pos' neg neg' s t]
  change x.encoded E t T w v =
    (∑ y : x.Fixed h, x.coefficient E T y • x.frame E t T w y.val) ↔ _
  rw [← x.output_encoded E t T w,(x.encoded_injective E t T w pos' neg' unit).eq_iff,
    LinearEquiv.eq_symm_apply]

end Fourier.RectangleSchedule.Geometry.Seam
