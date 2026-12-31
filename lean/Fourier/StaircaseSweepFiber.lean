import Fourier.StaircaseSweepFace

/-!
# The compacted tableau on a single staircase leg

On the exit fiber of a run the surviving interval is exactly the
suffix beyond the old filling. A swap of two survivors fixes the
pending matching and has the compacted Young matrix. The ordinary
unitary exhaustion argument then restricts an arbitrary superposition.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Tile
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid Young Strip Contents Young.StripSeed Equiv

variable {n m a : ℕ} {s : Orientation} {ν : Shape a} {μ : Shape m}

abbrev Ext (V : Tableau ν) (μ : Shape m) := {T : Tableau μ // Extends V T}

structure Fiber (W : Tile n) (c : Bool) (s : Orientation) (V : Tableau ν) (μ : Shape m) where
  rank : Retained (W.side c).size m
  base : a = rank.p 0
  x : Ext V μ → W.LabelAt s
  bits : ∀ T S, (x T).bits = (x S).bits
  reads : ∀ T, rank.Reads (W.side c).slots (W.height c) (W.face c s (x T)).shape T.val
  away : ∀ T S i, i ≤ n-(W.side c).hi+W.height c ∨ n-(W.side c).lo+W.height c ≤ i →
    (W.face c s (x T)).shape i = (W.face c s (x S)).shape i

namespace Fiber
variable {W : Tile n} {c : Bool} {V : Tableau ν} (F : W.Fiber c s V μ)

abbrev letter (i : Fin F.rank.count) := F.rank.interval.slot i
abbrev group (i j : Fin F.rank.count) := swap (F.letter i) (F.letter j)
abbrev kernel (i j : Fin F.rank.count) :=
  ((W.side c).slots.rowBand s (W.height_le c) (F.rank.transpose i j)).kernel

theorem free (T : Ext V μ) (i : Fin F.rank.count) (t : ℕ) :
    booked (W.face c s (F.x T)).bits ((W.side c).slots.offset+(F.rank.select i).val,t) = 0 := by
  have hi := (F.rank.select i).isLt
  have cap := (W.side c).fit
  refine raised_unmarked _ (show (W.side c).slots.offset+(F.rank.select i).val < n by
    change (W.side c).lo + _ < n; omega)
    (W.edge_at c (Nat.le_add_right _ _) (Nat.add_lt_add_left hi _)) ?_ t
  rw [Nat.add_assoc (W.side c).slots.offset _ 1,F.reads T _ hi,F.reads T _ hi.le,
    path_card _ (F.rank.bound hi),path_card _ (F.rank.bound hi.le)]
  obtain ⟨l,r⟩ := F.rank.at_select i
  exact r.trans (congrArg (· + 1) l.symm)

theorem marks (T S : Ext V μ) (i j : Fin F.rank.count) :
    (F.kernel i j).Mark (W.face c s (F.x T)).bits (W.face c s (F.x S)).bits := by
  intro t z
  let B := (W.side c).slots.rowBand s (W.height_le c) (F.rank.transpose i j)
  rw [W.face_bits c (F.bits T S)]
  change _ = booked _ (image B.p t,z)
  by_cases e : t < (W.side c).slots.offset ∨ (W.side c).slots.offset+(W.side c).size ≤ t
  · rw [image_fixed B.support e]
  let l : Fin (W.side c).size := ⟨t-(W.side c).slots.offset,by omega⟩
  have eq : t = (W.side c).slots.offset+l.val := (Nat.add_sub_of_le (by omega : (W.side c).slots.offset ≤ t)).symm
  rw [eq,(W.side c).slots.local_name]
  by_cases hi : l = F.rank.select i
  · rw [hi,Retained.transpose,swap_apply_left,F.free S i,F.free S j]
  by_cases hj : l = F.rank.select j
  · rw [hj,Retained.transpose,swap_apply_right,F.free S i,F.free S j]
  rw [Retained.transpose,swap_apply_of_ne_of_ne hi hj]

theorem outside {i j : Fin F.rank.count} {T S : Tableau μ}
    (nz : (representation m).rep μ (F.group i j) T S ≠ 0) :
    Skew.Exterior F.rank.interval T S := by
  rw [group,letter,← Interval.embed_swap] at nz
  exact Skew.outside _ (swap i j) T S nz

theorem extends_iff {i j : Fin F.rank.count} {T S : Tableau μ}
    (nz : (representation m).rep μ (F.group i j) T S ≠ 0) :
    Extends V T ↔ Extends V S := by
  have he (t : Fin m) (u : Fin a) (eq : t.val = u.val) : T.box t = S.box t := by
    apply F.outside nz
    rw [F.rank.range_iff]
    have := F.base
    omega
  exact ⟨fun h t u eq => (he t u eq).symm.trans (h t u eq),
    fun h t u eq => (he t u eq).trans (h t u eq)⟩

theorem entry (i j : Fin F.rank.count) (T S : Ext V μ)
    (nz : (representation m).rep μ (F.group i j) T.val S.val ≠ 0) :
    (W.side c).slots.anyCarrier (axis c) s W.finish (F.rank.transpose i j)
      (Pi.single (F.x T) 1) (F.x S) =
    ((representation m).rep μ (F.group i j) S.val T.val : ℂ) := by
  have agree : (F.kernel i j).Agree (W.face c s (F.x T)) (W.face c s (F.x S)) :=
    ⟨F.marks T S i j,F.away T S⟩
  rw [W.matrix_entry c,BandKernel.coeff,if_pos agree]
  refine F.rank.transpose_weight (W.side c).slots (W.height_le c) (F.reads T) (F.reads S) i j ?_
  rwa [swap_symmetric]

theorem restrict_at (i j : Fin F.rank.count) (T : Ext V μ)
    (v : W.Target s) (z : Tableau μ → ℂ) (onFiber : ∀ S, z S.val = v (F.x S)) :
    (W.side c).slots.anyCarrier (axis c) s W.finish (F.rank.transpose i j) v (F.x T) =
    ∑ S, ((representation m).rep μ (F.group i j) T.val S : ℂ) * z S := by
  let D := (W.side c).slots.anyCarrier (axis c) s W.finish
  let g := F.rank.transpose i j
  have invol : ∀ w, D g (D g w) = w := by
    intro w
    have law := (W.side c).slots.anyCarrier_law (axis c) s W.finish
    have e : g * g = 1 := by
      simpa only [g,Retained.transpose,swap_inv] using inv_mul_cancel g
    exact (law.mul g g w).trans (by rw [e,law.one])
  let f := fun S : Tableau μ => if h : Extends V S then F.x ⟨S,h⟩ else F.x T
  have atT : f T.val = F.x T := dif_pos T.property
  rw [← atT]
  refine restrict_involution (D g) ((W.side c).slots.anyCarrier_unitary _ _ _ g) invol
    (F.letter i) (F.letter j) T.val f ?_ ?_ v z ?_
  · intro S nz
    have h := (F.extends_iff (i := i) (j := j) nz).mp T.property
    rw [atT,show f S = F.x ⟨S,h⟩ from dif_pos h]
    exact F.entry i j T ⟨S,h⟩ nz
  · intro S R hs hr eq
    have e := (F.extends_iff (i := i) (j := j) hs).mp T.property
    have d := (F.extends_iff (i := i) (j := j) hr).mp T.property
    have same := F.reads ⟨S,e⟩
    rw [show f S = F.x ⟨S,e⟩ from dif_pos e,show f R = F.x ⟨R,d⟩ from dif_pos d] at eq
    rw [eq] at same
    refine F.rank.read_inj (W.side c).slots same (F.reads ⟨R,d⟩) ?_
    intro l hl
    exact ((F.outside (i := i) (j := j) hs) l hl).symm.trans ((F.outside hr) l hl)
  · intro S nz
    have h := (F.extends_iff (i := i) (j := j) nz).mp T.property
    rw [show f S = F.x ⟨S,h⟩ from dif_pos h]
    exact (onFiber ⟨S,h⟩).symm

theorem swap_action {d : Orientation} {v : W.Source s} (ok : W.Signed s d v)
    (y : Tableau μ → ℂ) (onFiber : ∀ S, y S.val = W.ordinary s v (F.x S))
    (off : ∀ S, ¬ Extends V S → y S = 0)
    (i j : Fin m) (lo : F.rank.p 0 ≤ i.val) (hi : j.val < F.rank.p (W.side c).size)
    (lt : i.val < j.val) (T : Tableau μ) :
    (∑ S, ((representation m).rep μ (swap i j) T S : ℂ) * y S) =
      ((sign d c).phase : ℂ) * y T := by
  obtain ⟨u,hu⟩ := (F.rank.range_iff i).mpr ⟨lo,lt.trans hi⟩
  obtain ⟨w,hw⟩ := (F.rank.range_iff j).mpr ⟨lo.trans lt.le,hi⟩
  have ne : u ≠ w := fun e => (ne_of_lt (show i < j from lt)) (hu.symm.trans
    ((congrArg F.rank.interval.slot e).trans hw))
  have character := W.output_signed s ok c (F.rank.transpose u w)
  rw [F.rank.transpose_phase (sign d c) ne] at character
  rw [← hu,← hw]
  by_cases ht : Extends V T
  · have h := F.restrict_at u w ⟨T,ht⟩ (W.ordinary s v) y onFiber
    rw [character,Pi.smul_apply,smul_eq_mul,← onFiber] at h
    exact h.symm
  · rw [off T ht,mul_zero]
    apply Finset.sum_eq_zero
    intro S _
    by_cases nz : (representation m).rep μ (F.group u w) T S = 0
    · rw [nz,Complex.ofReal_zero,zero_mul]
    rw [off S (mt (F.extends_iff nz).mpr ht),mul_zero]

end Fiber
end Fourier.Staircase.Sweep.Tile
