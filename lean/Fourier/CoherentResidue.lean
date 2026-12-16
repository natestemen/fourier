import Fourier.WindowResidue
import Fourier.SignedWindow

/-!
# Coherent exterior implementation of the local signed window

Use a single integral boundary on the whole alphabet. Every allowed minor
contains its forced labels. This supplies the lower-neighbor constraint
for each minor, without imposing a separate old-order test on the stream.
Theorems below work both with the normalized local ratios and the shifted
residues. The latter require only unshifted residue data per minor.
-/

noncomputable section
namespace Fourier.SignedWindow.Data
open Equiv Exterior Triangular
open scoped Matrix Classical

variable {α β : Type} [LinearOrder α] [LinearOrder β] {k : ℕ} {d : Data α β}

/-- Integral contents after deleting blocked pairs. A pair of consecutive
old contents has an output at its lower endpoint. -/
structure IntegerBoundary (d : Data α β) where
  z : β → ℤ
  distinct : Function.Injective z
  output : ∀ b, d.q b = (z b : ℝ)
  input : ∀ a y, d.p a = some y → ∃ w : ℤ, y = w
  inputDistinct : Function.Injective d.p
  lower : ∀ a a' y, d.p a = some y → d.p a' = some (y+1) → ∃ b, d.q b = y

namespace IntegerBoundary

variable (g : IntegerBoundary d)

include g

omit [LinearOrder α] [LinearOrder β] in
theorem injective : Function.Injective d.q := by
  intro a b he
  rw [g.output, g.output] at he
  exact g.distinct (Int.cast_injective he)

omit [LinearOrder α] in
theorem separated (Q : d.Out k) : Separated (d.rows Q) :=
  separated_of_contents g.z g.distinct g.output Q

omit [LinearOrder β] in
theorem columns (P : d.In k) : Function.Injective (d.cols P) :=
  g.inputDistinct.comp (P.val.val.orderEmbOfFin P.val.property).injective

theorem spacing (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) :
    Spacing (d.rows Q ∘ τ) (d.cols P) :=
  spacing_of_int _ _ (fun i => ⟨_, g.output (word Q.val (τ i))⟩)
    (fun j y => g.input (word P.val j) y)

theorem lower_forced (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) :
    LowerForced (d.rows Q ∘ τ) (d.cols P) := by
  intro i j y hi hj
  obtain ⟨b, hb⟩ := g.lower (word P.val i) (word P.val j) y hi hj
  have hf : d.forceOut b := ⟨word P.val i, by rw [hb]; exact hi⟩
  obtain ⟨a, ha⟩ := (Q.val.val.orderIsoOfFin Q.val.property).surjective ⟨b, Q.property b hf⟩
  have hw : word Q.val a = b := congrArg Subtype.val ha
  exact ⟨τ.symm a, by simp [rows, hw, hb]⟩

end IntegerBoundary

/-- The source-weighted product of local entries, restricted by the two
chronological tests. -/
def localSum (t : ℝ → ℝ) (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) : ℝ :=
  ∑ σ with Admissible (d.rows Q ∘ τ) (d.cols P) σ,
    source (d.cols P) σ * ∏ i, localEntry (d.rows Q ∘ τ) (d.cols P)
      (d.row ∘ word Q.val ∘ τ) (d.col ∘ word P.val) σ t i

theorem localSum_eq (g : IntegerBoundary d) (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0)
    (Q : d.Out k) (τ : Perm (Fin k)) (l : Legal (d.rows Q ∘ τ)) (P : d.In k) :
    localSum t Q τ P = pathSum Q τ P := by
  have iq := ((g.separated Q).injective _).comp τ.injective
  unfold localSum pathSum
  rw [local_sum _ _ _ _ iq (g.columns P) l (g.spacing Q τ P) (g.lower_forced Q τ P) t ht]
  rw [← sum_clearedW _ _ _ _ iq l, Finset.sum_filter]
  refine Finset.sum_congr rfl fun σ _ => ?_
  split
  · rfl
  · exact inadmissible_zero _ _ _ _ σ (by assumption)

/-- A pair of spectator factors for each selected minor. They can depend
on the two subsets, but never on the order in which the letters appear. -/
structure Spectators (d : Data α β) (k : ℕ) where
  row : d.Out k → d.In k → Fin k → ℝ
  col : d.Out k → d.In k → Fin k → ℝ
  scale : ℝ → ℝ
  data : ∀ Q P, ResidueData (d.rows Q) (d.cols P) (d.row ∘ word Q.val)
    (d.col ∘ word P.val) (row Q P) (col Q P) scale

/-- Input coefficient times a product of entries of the shifted lists. -/
def residueSum (u : d.Spectators k) (Q : d.Out k) (τ : Perm (Fin k)) (P : d.In k) : ℝ :=
  ∑ σ with Admissible (d.rows Q ∘ τ) (d.cols P) σ,
    source (d.cols P) σ * ∏ i, residueStep (d.rows Q ∘ τ) (d.cols P)
      σ (u.row Q P ∘ τ) (u.col Q P) i

theorem residueSum_eq (g : IntegerBoundary d) (u : d.Spectators k)
    (Q : d.Out k) (τ : Perm (Fin k)) (l : Legal (d.rows Q ∘ τ)) (P : d.In k) :
    residueSum u Q τ P = pathSum Q τ P := by
  have iq := ((g.separated Q).injective _).comp τ.injective
  have D := (u.data Q P).permute _ _ _ _ _ _ _ τ
  rw [← localSum_eq g u.scale D.scale Q τ l P]
  unfold residueSum localSum
  refine Finset.sum_congr rfl fun σ hσ => ?_
  have ok := (Finset.mem_filter.mp hσ).2
  have ho := ok.oldLegal _ _ _ (g.lower_forced Q τ P)
  simp only [residueStep_eq _ _ σ _ _ _ _ _ iq (g.columns P) ok (g.spacing Q τ P) l ho D]
  rfl

variable [Fintype α] [Fintype β] {Ω : Type} (L : d.Alphabet k Ω)

/-- Local-product version of the coherent window theorem. An isometric
stream need be identified only at the legal output words. -/
theorem coherent_local [Fintype Ω] (g : IntegerBoundary d) (t : ℝ → ℝ) (ht : ∀ x, t x ≠ 0)
    (S : Matrix Ω (d.In k) ℂ) (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (paths : ∀ Q τ l P, S (L.label Q τ l) P = (localSum t Q τ P : ℂ)) :
    S = signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
      Subtype.val Subtype.val := by
  apply coherent_window L S hS hU g.injective g.separated
  intro Q τ l P
  rw [paths, localSum_eq g t ht Q τ l P]

/-- The same conclusion for the shifted Cauchy entries, allowing
additional physical output sectors without assuming their amplitudes. -/
theorem coherent_residue [Fintype Ω] (g : IntegerBoundary d) (u : d.Spectators k)
    (S : Matrix Ω (d.In k) ℂ) (hS : Sᴴ * S = 1) (hU : d.particleᴴ * d.particle = 1)
    (paths : ∀ Q τ l P, S (L.label Q τ l) P = (residueSum u Q τ P : ℂ)) :
    S = signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
      Subtype.val Subtype.val := by
  apply coherent_window L S hS hU g.injective g.separated
  intro Q τ l P
  rw [paths, residueSum_eq g u Q τ l P]

/-- Direct definition of the selected, padded stream by its shifted
residues, with every other output assigned zero. -/
def residueStream (u : d.Spectators k) : Matrix Ω (d.In k) ℂ :=
  Matrix.of fun ω P => ∑ Q : d.Out k, ∑ τ : Perm (Fin k),
    if l : Legal (d.rows Q ∘ τ) then
      if ω = L.label Q τ l then (residueSum u Q τ P : ℂ) else 0
    else 0

/-- The explicit residue stream implements the coherent exterior product.
This equality needs neither an assumed path identity nor an isometry
hypothesis on either matrix. -/
theorem residueStream_eq (g : IntegerBoundary d) (u : d.Spectators k) :
    residueStream L u =
      signed L * ((wedge β k)ᴴ * tensor k d.particle * wedge α k).submatrix
        Subtype.val Subtype.val := by
  rw [sandwich]
  change residueStream L u = signed L * d.block k
  ext ω P
  rw [residueStream, Matrix.of_apply, Matrix.mul_apply]
  refine Finset.sum_congr rfl fun Q _ => ?_
  rw [signed, Matrix.of_apply, Finset.sum_mul]
  refine Finset.sum_congr rfl fun τ _ => ?_
  by_cases l : Legal (d.rows Q ∘ τ)
  · simp only [dif_pos l, ite_mul, zero_mul, residueSum_eq g u Q τ l P,
      pathSum_eq Q τ P (g.separated Q) l]
  · simp [l]

end Fourier.SignedWindow.Data
