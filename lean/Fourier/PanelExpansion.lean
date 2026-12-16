import Fourier.PanelJoin

/-!
# No leakage from the output rectangle

On a fixed virtual chain the destination end states are orthonormal.
Their span contains the entire exchanged Young vector. Consequently
projection on these states represents a change of basis with no
measurement or renormalization.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Seam
open Contents Young Young.Cut.Panel Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} (x : g.Seam r q q)
    (E : Exchanged g h Z q) (T : Fill h.right)

def destination (y : x.Fixed h) : Tableau x.virtualSeries.top → ℂ :=
  (y.val.imageAt E.total_eq).wave (singleRoot T)

theorem fixed_unique (u v : x.Fixed h) (U : Tableau x.virtualSeries.top)
    (a : x.destination E T u U ≠ 0) (b : x.destination E T v U ≠ 0) : u = v := by
  have hb := u.val.end_bits v.val
  have eq := rowWave_unique (g := h) (i := r)
    (F := fun i => u.val.shape (r-i+q)) (G := fun i => v.val.shape (r-i+q))
    (fun i _ => Cut.same_card hb _) U (left_ne_zero_of_mul a) (left_ne_zero_of_mul b)
  refine Subtype.ext (Cut.ext hb (funext fun i => ?_))
  by_cases small : i ≤ q
  · rw [u.property _ small,v.property _ small]
  by_cases large : r+q ≤ i
  · rw [u.val.end_shape _ large,v.val.end_shape _ large]
  have e := eq (r+q-i) (by omega)
  simpa only [show r-(r+q-i)+q = i by omega] using e

theorem destination_orthogonal : Wave.Orthonormal (x.destination E T) := by
  intro u v
  by_cases same : u = v
  · subst v
    rw [if_pos rfl]
    have top : x.virtualSeries.top.val = u.val.imageSeries.D r :=
      (u.property _ le_rfl).symm.trans u.val.same_endpoint.symm
    have e := chain_inner (g := h) (F := u.val.imageSeries.D) (B := x.virtualSeries.top)
      (singleRoot T) (singleRoot T) u.val.imageSeries.valid top
    have eq : u.val.imageSeries.D 0 = h.right := u.val.end_shape _ le_rfl
    rw [eq,rootDot_single,if_pos rfl] at e
    exact e
  rw [if_neg same]
  refine Finset.sum_eq_zero fun U _ => ?_
  by_cases a : x.destination E T u U = 0
  · rw [a,map_zero,zero_mul]
  have b : x.destination E T v U = 0 := by_contra fun nz => same (x.fixed_unique E T u v U a nz)
  rw [b,mul_zero]

def exchanged : Tableau x.virtualSeries.top → ℂ :=
  acts x.virtualSeries.top (x.imageSeries.physical Z).perm (x.imageSeries.wave (singleRoot T))

def coefficient := Wave.read (x.destination E T) (x.exchanged (Z := Z) T)

variable (left : h.left = g.left) (right : h.right = g.right)
  (pos : ∀ i < r, g.sign (row i) = .horizontal)
  (pos' : ∀ i < r, h.sign (row i) = .horizontal)
  (sg : ∀ j < q, h.sign (col j) = g.sign (col j))

include left sg in
theorem chains_le :
    Submodule.span ℂ (Young.Cut.Panel.chains h r x.virtualSeries.top T) ≤
      LinearMap.range (Wave.synth (x.destination E T)) := by
  refine Submodule.span_le.mpr ?_
  rintro z ⟨F,c,rfl⟩
  refine ⟨Pi.single (x.join E left sg c) 1,?_⟩
  rw [Wave.synth_one]
  exact x.join_wave E left sg c T

include E right pos pos' in
theorem source_mem : x.exchanged (Z := Z) T ∈ Submodule.span ℂ (Young.Cut.Panel.chains h r x.virtualSeries.top T) := by
  have base : x.imageSeries.D 0 = h.right := (x.end_shape _ le_rfl).trans right.symm
  have lengths (i : Fin r) : h.capacity (row (Z.perm i).val) = x.imageSeries.amount i.val :=
    (E.rows i).trans (x.public_size i).symm
  exact x.imageSeries.moved_span Z h base lengths pos pos' T

include left right pos pos' sg in
theorem full_expansion :
    Wave.synth (x.destination E T) (x.coefficient E T) = x.exchanged (Z := Z) T :=
  ((x.destination_orthogonal E T).fixed _).mpr
    (x.chains_le E T left sg (x.source_mem E T right pos pos'))

end Fourier.RectangleSchedule.Geometry.Seam
