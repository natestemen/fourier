import Fourier.StaircaseSweepRegisters

/-!
# The two directions of the packed-input wiring

Both diagrams and every pending bit can be recovered by reading the
same old words and the same matching at the two sets of cut points.
The resulting label map is injective on the entire support, including
coherent superpositions of different contracted inputs.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry
open RectangleSchedule.Geometry.Inbound Young Strip

variable {n : ℕ} {s : Orientation} (W : Tile n) (Y : W.place.Exit s)
    (A : W.Shapes) (d : Orientation) (a : W.Draws Y A d)

def smallMask := W.stripMask Y A d a.2.val.2.2.val.val

theorem small_labels :
    let x := W.thinLabel Y A d a
    rowIndex (g := W.place.active Y) x (W.thin Y) = a.2.val.1 ∧
    colIndex (g := W.place.active Y) x (W.thin Y) = a.2.val.2.1 ∧
    ticket (W.place.signs Y) x = W.smallMask Y A d a := by
  have h := W.relabelled Y A d a
  refine ⟨congrArg Prod.fst h,congrArg (fun z => z.2.1) h,?_⟩
  exact (W.mask_inverse Y A d _).symm.trans
    (congrArg (fun z => W.stripMask Y A d z.2.2.val.val) h)

theorem small_support :
    lookup (W.place.signs Y) (W.thinLabel Y A d a)
      (chain (W.thinLabel Y A d a) 0) a.2.val.1 a.2.val.2.1 (W.smallMask Y A d a) ≠ 0 := by
  obtain ⟨h,k,b⟩ := W.small_labels Y A d a
  rw [← h,← k,← b,Slice.own_lookup (W.place.signs Y) (W.thin Y) s (fun _ _ => rfl),
    if_pos rfl]
  exact one_ne_zero

theorem small_bits : (W.thinLabel Y A d a).bits =
    readBits (W.place.active Y) W.rows.size W.cols.size (W.smallMask Y A d a) :=
  (lookup_bits _ _ (W.small_support Y A d a)).symm

theorem small_shape : (W.thinLabel Y A d a).shape =
    readShape (W.place.active Y) W.rows.size W.cols.size
      a.2.val.1 a.2.val.2.1 (W.smallMask Y A d a) :=
  (lookup_shape _ _ (W.small_support Y A d a)).symm

theorem large_bits : a.1.bits = readBits (W.bundle Y A d)
    (W.runs A d false) (W.runs A d true) a.2.val.2.2.val.val :=
  (lookup_bits (W.mixed Y A d) a.1 (K := chain a.1 0)
    (P := a.2.val.1) (S := a.2.val.2.1) (b := a.2.val.2.2.val.val) a.2.property).symm

theorem large_shape : a.1.shape = readShape (W.bundle Y A d)
    (W.runs A d false) (W.runs A d true) a.2.val.1 a.2.val.2.1 a.2.val.2.2.val.val :=
  (lookup_shape (W.mixed Y A d) a.1 (K := chain a.1 0)
    (P := a.2.val.1) (S := a.2.val.2.1) (b := a.2.val.2.2.val.val) a.2.property).symm

def wiring : W.Input Y where
  bits := readBits (W.place.active Y) W.rows.size W.cols.size (W.smallMask Y A d a)
  shape := readShape (W.place.active Y) W.rows.size W.cols.size
    a.2.val.1 a.2.val.2.1 (W.smallMask Y A d a)
  start := by rw [← small_shape];exact Geometry.Cut.start _
  finish i hi := by rw [← small_shape];exact Geometry.Cut.finish _ i hi
  link i e h := by rw [← small_bits,← small_shape];exact Geometry.Cut.link _ _ _ h

theorem wiring_eq : W.wiring Y A d a = W.thinLabel Y A d a :=
  Geometry.Cut.ext (W.small_bits Y A d a).symm (W.small_shape Y A d a).symm

theorem wiring_nz : W.incomingProfile Y A d a.1 (W.wiring Y A d a) ≠ 0 := by
  rw [W.wiring_eq,W.exact_amplitude]
  exact W.nonzero Y A d a

theorem wiring_unique {y : W.Packed Y A d}
    (h : W.incomingProfile Y A d y (W.wiring Y A d a) ≠ 0) : y = a.1 :=
  lookup_unique (W.mixed Y A d) y h (W.wiring_nz Y A d a)

theorem wiring_injective : Function.Injective (W.wiring Y A d) := by
  rintro ⟨y,z⟩ ⟨y',z'⟩ e
  have h := W.wiring_nz Y A d ⟨y,z⟩
  rw [e] at h
  obtain rfl : y = y' := W.wiring_unique Y A d ⟨y',z'⟩ h
  rw [W.wiring_eq,W.wiring_eq] at e
  have h' : z = z' := (W.registers Y A d y).symm.injective (Subtype.ext e)
  rw [h']

theorem wiring_sum (v : W.Input Y → ℂ) (y : W.Packed Y A d) :
    W.launch Y A d v y = ∑ t : W.Draw Y A d y,
      v (W.wiring Y A d ⟨y,t⟩) * conj (W.amplitude Y A d ⟨y,t⟩) := by
  let f := fun t : W.Draw Y A d y => W.wiring Y A d ⟨y,t⟩
  have inj : Function.Injective f := by
    intro t u e
    exact eq_of_heq (Sigma.mk.inj (W.wiring_injective Y A d e)).2
  change (∑ x, v x * conj (W.incomingProfile Y A d y x)) = _
  symm
  refine Fintype.sum_of_injective f inj _ _ ?_ ?_
  · intro x off
    have zero : W.incomingProfile Y A d y x = 0 := by
      by_contra nz
      refine off ⟨W.registers Y A d y ⟨x,nz⟩,?_⟩
      rw [show f _ = _ from W.wiring_eq Y A d _]
      exact congrArg Subtype.val ((W.registers Y A d y).symm_apply_apply ⟨x,nz⟩)
    simp [zero]
  · intro t
    dsimp only [f]
    rw [W.wiring_eq,← W.exact_amplitude]

theorem clean_launch {v : W.Source s} (ok : W.AllLines A s d v) :
    W.incoming Y v (W.wiring Y A d a) =
      W.launch Y A d (W.incoming Y v) a.1 * W.amplitude Y A d a := by
  refine (congrFun (W.image Y ok) _).symm.trans ?_
  change (∑ y, W.launch Y A d (W.incoming Y v) y *
    W.incomingProfile Y A d y (W.wiring Y A d a)) = _
  rw [Fintype.sum_eq_single a.1]
  · rw [W.wiring_eq,W.exact_amplitude]
  · intro y ne
    exact mul_eq_zero_of_right _ (by_contra fun h => ne (W.wiring_unique Y A d a h))

theorem unused {v : W.Source s} (ok : W.AllLines A s d v) (x : W.Input Y)
    (off : x ∉ Set.range (W.wiring Y A d)) : W.incoming Y v x = 0 := by
  refine (congrFun (W.image Y ok) _).symm.trans ?_
  change (∑ y, W.launch Y A d (W.incoming Y v) y * W.incomingProfile Y A d y x) = 0
  apply Finset.sum_eq_zero
  intro y _
  apply mul_eq_zero_of_right
  by_contra nz
  refine off ⟨⟨y,W.registers Y A d y ⟨x,nz⟩⟩,?_⟩
  rw [W.wiring_eq]
  exact congrArg Subtype.val ((W.registers Y A d y).symm_apply_apply ⟨x,nz⟩)

end Fourier.Staircase.Sweep.Tile
