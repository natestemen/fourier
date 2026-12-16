import Fourier.SingletonExit

/-!
# Compacted Young action on one output fiber

Fix the exterior data and vary one tableau through extensions of its
base. For any pair of surviving positions the physical transposition
has the exact Young matrix on this fiber, with no amplitude leaking
from its orthogonal complement.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Young Strip Contents Young.StripSeed Equiv

variable {n k b m d : ℕ} {s : Orientation} {μ : Shape m} {ν : Shape d}

abbrev Extensions (V : Tableau ν) (μ : Shape m) := {T : Tableau μ // Extends V T}

structure LineFiber (q : Window n b) (c : Bool) (U : Slots n k) (s : Orientation)
    (V : Tableau ν) (μ : Shape m) where
  rank : Retained k m
  base : d ≤ rank.p 0
  x : Extensions V μ → q.LabelAt s
  bits : ∀ T S, (x T).bits = (x S).bits
  reads : ∀ T, rank.Reads U (q.height c) (q.face c s (x T)).shape T.val
  exterior : ∀ T S,
    (∀ i ≤ m, i ≤ rank.p 0 ∨ rank.p k ≤ i → path T.val i = path S.val i) →
    ∀ i, i ≤ n-(U.offset+k)+q.height c ∨ n-U.offset+q.height c ≤ i →
      (q.face c s (x T)).shape i = (q.face c s (x S)).shape i

namespace LineFiber
variable {q : Window n b} {c : Bool} {U : Slots n k} {V : Tableau ν}
  (F : q.LineFiber c U s V μ)

abbrev letter (i : Fin F.rank.count) := F.rank.interval.slot i
abbrev group (i l : Fin F.rank.count) := swap (F.letter i) (F.letter l)
abbrev kernel (i l : Fin F.rank.count) :=
  (U.rowBand s (q.height_le c) (F.rank.transpose i l)).kernel

theorem free (inside : q.Inside c U) (T : Extensions V μ)
    (i : Fin F.rank.count) (t : ℕ) :
    booked (q.face c s (F.x T)).bits (U.offset+(F.rank.select i).val,t) = 0 := by
  have hi := (F.rank.select i).isLt
  have cap := U.fit
  refine raised_unmarked _ (by omega)
    (q.edge_at c (inside.1.trans (Nat.le_add_right _ _))
      (lt_of_lt_of_le (Nat.add_lt_add_left hi _) inside.2)) ?_ t
  rw [Nat.add_assoc U.offset _ 1,F.reads T _ hi,F.reads T _ hi.le,
    path_card _ (F.rank.bound hi),path_card _ (F.rank.bound hi.le)]
  obtain ⟨a,b⟩ := F.rank.at_select i
  exact b.trans (congrArg (· + 1) a.symm)

theorem marks (inside : q.Inside c U) (T S : Extensions V μ) (i l : Fin F.rank.count) :
    (F.kernel i l).Mark (q.face c s (F.x T)).bits (q.face c s (F.x S)).bits := by
  intro t z
  let B := U.rowBand s (q.height_le c) (F.rank.transpose i l)
  rw [q.face_bits c (F.bits T S)]
  change _ = booked _ (image B.p t,z)
  by_cases e : t < U.offset ∨ U.offset+k ≤ t
  · rw [image_fixed B.support e]
  let a : Fin k := ⟨t-U.offset,by omega⟩
  have eq : t = U.offset+a.val := (Nat.add_sub_of_le (by omega : U.offset ≤ t)).symm
  rw [eq,U.local_name]
  by_cases hi : a = F.rank.select i
  · rw [hi,Retained.transpose,swap_apply_left,F.free inside S i,F.free inside S l]
  by_cases hl : a = F.rank.select l
  · rw [hl,Retained.transpose,swap_apply_right,F.free inside S i,F.free inside S l]
  rw [Retained.transpose,swap_apply_of_ne_of_ne hi hl]

theorem outside {i l : Fin F.rank.count} {T S : Tableau μ}
    (nz : (representation m).rep μ (F.group i l) T S ≠ 0) :
    Skew.Exterior F.rank.interval T S := by
  rw [group,letter,← Interval.embed_swap] at nz
  exact Skew.outside _ (swap i l) T S nz

theorem extends_iff {i l : Fin F.rank.count} {T S : Tableau μ}
    (nz : (representation m).rep μ (F.group i l) T S ≠ 0) :
    Extends V T ↔ Extends V S := by
  have he (t : Fin m) (u : Fin d) (eq : t.val = u.val) : T.box t = S.box t := by
    apply F.outside nz
    rw [F.rank.range_iff]
    have := F.base
    omega
  exact ⟨fun h t u eq => (he t u eq).symm.trans (h t u eq),
    fun h t u eq => (he t u eq).trans (h t u eq)⟩

theorem shapes {i l : Fin F.rank.count} {T S : Extensions V μ}
    (nz : (representation m).rep μ (F.group i l) T.val S.val ≠ 0) :
    ∀ a, (F.kernel i l).exterior a →
      (q.face c s (F.x T)).shape a = (q.face c s (F.x S)).shape a := by
  apply F.exterior
  intro a ha out
  apply common_prefix _ _ ha
  have same := F.outside nz
  rcases out with lo|hi
  · left;exact fun i hi => same i (by rw [F.rank.range_iff];omega)
  · right;exact fun i lo => same i (by rw [F.rank.range_iff];omega)

theorem entry (inside : q.Inside c U) (i l : Fin F.rank.count) (T S : Extensions V μ)
    (nz : (representation m).rep μ (F.group i l) T.val S.val ≠ 0) :
    U.anyCarrier (axis (q.key c)) s q.finish (F.rank.transpose i l)
      (Pi.single (F.x T) 1) (F.x S) =
    ((representation m).rep μ (F.group i l) S.val T.val : ℂ) := by
  have agree : (F.kernel i l).Agree (q.face c s (F.x T)) (q.face c s (F.x S)) :=
    ⟨F.marks inside T S i l,F.shapes nz⟩
  rw [q.entry c _ inside,BandKernel.coeff,if_pos agree]
  refine F.rank.transpose_weight U (q.height_le c) (F.reads T) (F.reads S) i l ?_
  rwa [swap_symmetric]


/-- Exact physical action at the represented index. The entries outside
the compacted support of its Young row need no further hypotheses. -/
theorem restrict_at (inside : q.Inside c U) (i l : Fin F.rank.count) (T : Extensions V μ)
    (v : q.Target s) (z : Tableau μ → ℂ) (onFiber : ∀ S, z S.val = v (F.x S)) :
    U.anyCarrier (axis (q.key c)) s q.finish (F.rank.transpose i l) v (F.x T) =
    ∑ S, ((representation m).rep μ (F.group i l) T.val S : ℂ) * z S := by
  let D := U.anyCarrier (axis (q.key c)) s q.finish
  let g := F.rank.transpose i l
  have invol : ∀ w, D g (D g w) = w := by
    intro w
    have law := U.anyCarrier_law (axis (q.key c)) s q.finish
    have e : g * g = 1 := by
      simpa only [g,Retained.transpose,swap_inv] using inv_mul_cancel g
    exact (law.mul g g w).trans (by rw [e,law.one])
  let f := fun S : Tableau μ => if h : Extends V S then F.x ⟨S,h⟩ else F.x T
  have atT : f T.val = F.x T := dif_pos T.property
  rw [← atT]
  refine restrict_involution (D g) (U.anyCarrier_unitary _ _ _ g) invol
    (F.letter i) (F.letter l) T.val f ?_ ?_ v z ?_
  · intro S nz
    have h := (F.extends_iff (i := i) (l := l) nz).mp T.property
    rw [atT,show f S = F.x ⟨S,h⟩ from dif_pos h]
    exact F.entry inside i l T ⟨S,h⟩ nz
  · intro S R hs hr eq
    have e := (F.extends_iff (i := i) (l := l) hs).mp T.property
    have d := (F.extends_iff (i := i) (l := l) hr).mp T.property
    have same := F.reads ⟨S,e⟩
    rw [show f S = F.x ⟨S,e⟩ from dif_pos e,show f R = F.x ⟨R,d⟩ from dif_pos d] at eq
    rw [eq] at same
    refine F.rank.read_inj U same (F.reads ⟨R,d⟩) ?_
    intro a ha
    exact ((F.outside (i := i) (l := l) hs) a ha).symm.trans ((F.outside hr) a ha)
  · intro S nz
    have h := (F.extends_iff (i := i) (l := l) nz).mp T.property
    rw [show f S = F.x ⟨S,h⟩ from dif_pos h]
    exact (onFiber ⟨S,h⟩).symm

theorem eigen (inside : q.Inside c U) (i l : Fin F.rank.count) {w : ℂ}
    (v : q.Target s) (z : Tableau μ → ℂ) (onFiber : ∀ S, z S.val = v (F.x S))
    (off : ∀ S, ¬ Extends V S → z S = 0)
    (signed : U.anyCarrier (axis (q.key c)) s q.finish (F.rank.transpose i l) v = w • v)
    (T : Tableau μ) :
    (∑ S, ((representation m).rep μ (F.group i l) T S : ℂ) * z S) = w * z T := by
  by_cases ht : Extends V T
  · have h := F.restrict_at inside i l ⟨T,ht⟩ v z onFiber
    rw [signed,Pi.smul_apply,smul_eq_mul,← onFiber] at h
    exact h.symm
  · rw [off T ht,mul_zero]
    apply Finset.sum_eq_zero
    intro S _
    by_cases nz : (representation m).rep μ (F.group i l) T S = 0
    · simp [nz]
    rw [off S (mt (F.extends_iff nz).mpr ht),mul_zero]

end LineFiber
end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
