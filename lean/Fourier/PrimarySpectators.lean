import Fourier.PrimaryRaw
import Fourier.PrimaryFactors

/-!
# The old column chain is copied exactly

The moved table determines every old column width. At those widths,
two old column waves with a common endpoint are orthogonal unless
their entire diagram sequences agree. The agreeing wave has norm one.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open UnitGrid Young Young.Cut.Panel Edge
variable {g h : Geometry} {r q j i : ℕ} {Z : Plan r}

namespace Packet
variable {L R K L' R' K' : YoungDiagram} {d d' : ℕ} (u : Packet L R K d)
    (hl : L = L') (hr : R = R') (hd : d = d') (hk : K = K')

def rebased : Packet L' R' K' d' := hk ▸ (u.transport hl hr hd)

theorem rebased_col (F : ∀ A B : YoungDiagram, Fill A → Fill B → ℂ) (eq : u.col = F K R) :
    (u.rebased hl hr hd hk).col = F K' R' := by
  subst L' R' K' d'
  exact eq

theorem rebased_row (F : ∀ A : YoungDiagram, Fill A → ℂ) (eq : u.row = F L) :
    (u.rebased hl hr hd hk).row = F L' := by
  subst L' R' K' d'
  exact eq

theorem rebased_assign (b : Full L d) :
    (u.rebased hl hr hd hk).assign (changeMask (congrArg YoungDiagram.card hl) hd b) = u.assign b := by
  subst L' R' K' d';rfl

end Packet

namespace Inbound
variable (s : g.Opposite r q) (t : h.Opposite r q)
  (x : g.OpenInput r q) (y : h.OpenInput r q)

theorem toll_sizes {j : ℕ} (up : i ≤ q) (lo : j ≤ i) (u : g.Seam r q j) (v : h.Seam r q j)
    (left : Fits x u) (right : Fits y v) (nz : toll s t Z u v ≠ 0) :
    (chain x i).card = (chain y i).card := by
  rcases lo.eq_or_lt with e|lt
  · subst j
    have h : u.bands.Follows v.bands Z := of_not_not fun bad => nz (toll_zero _ _ _ _ bad)
    rw [left i le_rfl,right i le_rfl]
    simpa only [Series.cut,Seam.bands,Nat.sub_zero] using h.start
  · have step := lt.trans_le up
    rw [toll,dif_pos step] at nz
    exact toll_sizes up lt _ _ (left.next s step) (right.next t step) (right_ne_zero_of_mul nz)
termination_by i-j
decreasing_by omega

include s t in
theorem charge_sizes (e : Exchanged g h Z q) (nz : charge x y Z ≠ 0) (i : ℕ) (hi : i ≤ q) :
    (chain x i).card = (chain y i).card :=
  toll_sizes s t x y hi (Nat.zero_le _) _ _ (initialFits x) (initialFits y)
    ((first_charge s t x y e).trans_ne nz)

def identical := ∀ i ≤ q, chain x i = chain y i

variable (hl : g.left = h.left) (hr : g.right = h.right) (hd : g.rest q 0 = h.rest q 0)
    (hk : chain x 0 = chain y 0)

def source := (data s x).rebased hl hr hd hk

theorem source_col (Q : Fill (chain y 0)) :
    (source s x y hl hr hd hk).col Q = g.byColumn.chainAmp (chain x) q (singleRoot Q) := by
  unfold source
  rw [Packet.rebased_col _ _ _ _ _ (fun _ _ V => g.byColumn.chainAmp (chain x) q (singleRoot V))
    rfl]

theorem source_row :
    (source s x y hl hr hd hk).row = g.rowWave (EndSpace.inputRows x) r := by
  unfold source
  rw [Packet.rebased_row _ _ _ _ _ (fun _ => g.rowWave (EndSpace.inputRows x) r) rfl]

theorem source_assign (e : Exchanged g h Z q) (b : g.Pending q 0) :
    (source s x y hl hr hd hk).assign (imageMask e b) = assignment s x b :=
  (data s x).rebased_assign hl hr hd hk b

theorem column_copy (Q : Fill (chain y 0))
    (signs : ∀ j < q, g.sign (col j) = h.sign (col j))
    (sizes : ∀ i ≤ q, (chain x i).card = (chain y i).card) :
    (source s x y hl hr hd hk).columnProduct (data t y) Q = if identical x y then 1 else 0 := by
  have same : ∀ j < q, g.byColumn.sign (row j) = h.byColumn.sign (row j) := signs
  rw [Packet.columnProduct,source_col]
  change (∑ S : Fill h.right, conj (g.byColumn.chainAmp (chain x) q (singleRoot Q) S) *
      columnState y Q S) = _
  split
  · rename_i eq
    have one (S : Fill h.right) :
        g.byColumn.chainAmp (chain x) q (singleRoot Q) S = columnState y Q S := by
      rw [columnState,chainAmp,chainAmp,wave_congr _ eq,row_sign_congr _ same,hk]
    simp_rw [one]
    exact column_norm y Q
  · rename_i bad
    refine Finset.sum_eq_zero fun S _ => ?_
    by_contra nz
    have ng : g.byColumn.rowWave (chain x) q S ≠ 0 :=
      fun z => left_ne_zero_of_mul nz (by rw [chainAmp,z,zero_mul,map_zero])
    have nh : h.byColumn.rowWave (chain y) q S ≠ 0 :=
      left_ne_zero_of_mul (right_ne_zero_of_mul nz)
    rw [row_sign_congr _ same] at ng
    exact bad (rowWave_unique sizes _ ng nh)

end Inbound
end Fourier.RectangleSchedule.Geometry
