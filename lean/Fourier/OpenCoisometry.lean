import Fourier.OpenPrepared

/-!
# Coisometry of open compression

Every grouped input, even at nonempty external diagrams, embeds
losslessly into the thinner input geometry. Its output has the two
required prefixes and all unit-width sign constraints are vacuous.
The adjoint identity then proves orthonormality of the actual local
coefficients on the entire grouped input space.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Young Young.Cut.Panel Young.StripSeed Contents Geometry Edge Geometry.EndSpace
variable {m m' k k' n n' : ℕ} {g h : Geometry} {r q R Q : ℕ}
  (s : g.Opposite r q) (t : h.Opposite R Q)

private theorem pin_entry (a : g.Ends) (x : g.OpenInput r q) :
    (Pi.single (a,x) 1 : g.Ends × g.OpenInput r q → ℂ) = pin a (Pi.single x 1) := by
  funext p
  obtain ⟨b,y⟩ := p
  by_cases h : b = a
  · subst b;simp [pin,Pi.single_apply]
  · simp [pin,h]

private theorem pin_base (a : g.Ends) (v : g.OpenOutput r q → ℂ)
    (l : Label (g.rank q)) (nz : boundaryOutput (pin a v) l ≠ 0) :
    Extends a.1 l.2.1 ∧ Extends a.2 l.2.2 := by
  change (∑ u : g.Ends × g.OpenOutput r q, pin a v u * endProfile u l) ≠ 0 at nz
  obtain ⟨⟨b,z⟩,_,h⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have e : b = a := by_contra fun e => left_ne_zero_of_mul h (by simp [pin,e])
  subst b
  exact end_based (a,z) l (right_ne_zero_of_mul h)

private theorem base_move {L R L' R' : YoungDiagram} (hl : L = L') (hr : R = R')
    (a : Fill R × Fill L) (e : n = n') (v : Label n → ℂ)
    (h : ∀ l, v l ≠ 0 → Extends a.1 l.2.1 ∧ Extends a.2 l.2.2) (l : Label n')
    (nz : moveLabel e v l ≠ 0) :
    Extends (Packet.ends hl hr a).1 l.2.1 ∧ Extends (Packet.ends hl hr a).2 l.2.2 := by
  subst L' R' n'
  exact h l nz

variable (hl : g.left = h.left) (hr : g.right = h.right) (e : h.rank Q = g.rank q)
  (last : g.rank q = rowRank g r) (thin : ∀ a, g.capacity a ≤ 1)

include hr last thin in
theorem decode_all (b : h.Ends × h.OpenInput R Q) :
    boundaryInput s (compressInput t s (baseEq hl).symm e.symm (Pi.single b 1)) =
      position (baseEq hl).symm e.symm (boundaryInput t (Pi.single b 1)) := by
  obtain ⟨a,y⟩ := b
  apply lossless s last (f := position (baseEq hl).symm e.symm
    (boundaryInput t (Pi.single (a,y) 1))) (T := (Packet.ends hl.symm hr.symm a).1)
    (U := (Packet.ends hl.symm hr.symm a).2)
  rw [shifted,pin_entry,onEnds_pin]
  constructor
  · exact base_move hl.symm hr.symm a e _ (pin_base a _)
  · intro i _ u v lo hi adj
    rw [rowRank] at hi
    have := thin (row i)
    omega
  · intro i _ u v lo hi adj
    rw [Geometry.rank] at hi
    have := thin (col i)
    omega

private theorem shifted_inner (a : m = m') (b : k = k') (v w : Young.Cut.Space m k) :
    (∑ p, ∑ l, conj (moveMask a b v p l) * moveMask a b w p l) =
      ∑ p, ∑ l, conj (v p l) * w p l := by subst m' k';rfl

private theorem shifted_adj (a : m = m') (b : k = k')
    (v : Young.Cut.Space m k) (w : Young.Cut.Space m' k') :
    (∑ p, ∑ l, conj (v p l) * moveMask a.symm b.symm w p l) =
      conj (∑ p, ∑ l, conj (w p l) * moveMask a b v p l) := by
  subst m' k'
  simp only [map_sum,map_mul,starRingEnd_self_apply]
  exact Finset.sum_congr rfl fun _ _ => Finset.sum_congr rfl fun _ _ => mul_comm _ _

theorem reverse_adj (a : g.rank 0 = h.rank 0) (x : g.Ends × g.OpenInput r q)
    (y : h.Ends × h.OpenInput R Q) :
    compressInput t s a.symm e.symm (Pi.single y 1) x =
      conj (compressInput s t a e (Pi.single x 1) y) := by
  change (∑ l : Index g q, conj (entry s x l) *
      position a.symm e.symm (boundaryInput t (Pi.single y 1)) l.1 l.2) =
    conj (∑ l : Index h Q, conj (entry t y l) *
      position a e (boundaryInput s (Pi.single x 1)) l.1 l.2)
  rw [Fintype.sum_prod_type,Fintype.sum_prod_type]
  exact shifted_adj a (rest_eq a e) (boundaryInput s _) (boundaryInput t _)

include hr last thin in
theorem compress_orthogonal (y z : h.Ends × h.OpenInput R Q) :
    (∑ x, conj (compressInput t s (baseEq hl).symm e.symm (Pi.single y 1) x) *
      compressInput t s (baseEq hl).symm e.symm (Pi.single z 1) x) =
      if y = z then 1 else 0 := by
  rw [← enter_inner s,decode_all s t hl hr e last thin,decode_all s t hl hr e last thin,
    position,shifted_inner,enter_inner]
  simp [Pi.single_apply,eq_comm]

end Fourier.RectangleSchedule.UnitGrid.Slice

namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Window
open Geometry Geometry.Inbound Strip Contents Layout Contents.Reading.Bank
variable {n b : ℕ} {s : Orientation}
variable (W : Window n b) (Y : W.place.Exit s) (sch : Schedule b)
    (zR : W.MemoryAt false) (zC : W.MemoryAt true)
    (hc : W.file (W.key true) = some zC)
    (x : (W.place.active Y).OpenInput W.rowsN W.colsN)
    (y z : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true))

include hc in
theorem reverse_entry (a b : (W.place.active Y).Ends) :
    Slice.compressInput (W.contracted_signs Y zR zC) (W.place.signs Y)
      rfl (W.contracted_top Y zR zC sch hc).symm (Pi.single (a,y) 1) (b,x) =
        if b = a then W.coefficient Y sch zR zC hc x y else 0 := by
  have top := W.contracted_top Y zR zC sch hc
  rw [Slice.reverse_adj (W.place.signs Y) (W.contracted_signs Y zR zC) top rfl,
    Slice.compressInput_direct (W.place.signs Y) (W.contracted_signs Y zR zC) rfl rfl top,
    Slice.direct_byShuffles _ _ _ _ _ (W.orient true) (fun _ _ => W.thin Y _) (fun _ _ => rfl),
    Slice.byShuffles_lookup _ _ _ _ _ (W.orient true) (W.thin Y) (fun _ _ => rfl),
    apply_ite (conj : ℂ → ℂ),starRingEnd_self_apply,map_zero]
  rfl

include hc in
theorem coefficient_orthogonal :
    (∑ x, conj (W.coefficient Y sch zR zC hc x y) * W.coefficient Y sch zR zC hc x z) =
      if y = z then 1 else 0 := by
  let a : (W.place.active Y).Ends := (Packet.reference _,Packet.reference _)
  have h := Slice.compress_orthogonal (W.place.signs Y) (W.contracted_signs Y zR zC) rfl rfl
    (W.contracted_top Y zR zC sch hc) (W.balance Y) (W.thin Y) (a,y) (a,z)
  rw [Fintype.sum_prod_type,Fintype.sum_eq_single a] at h
  · simpa only [reverse_entry W Y sch zR zC hc,if_pos rfl,Prod.mk.injEq,true_and] using h
  · intro c ne
    simp [reverse_entry W Y sch zR zC hc,ne]

include hc in
def groupedColumn := fun y x => W.coefficient Y sch zR zC hc x y

include hc in
theorem groupedColumn_orthonormal : Wave.Orthonormal (W.groupedColumn Y sch zR zC hc) :=
  W.coefficient_orthogonal Y sch zR zC hc

include hc in
def expandInput := Wave.synth (W.groupedColumn Y sch zR zC hc)

include hc in
theorem expandInput_isometry (u v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ) :
    (∑ x, conj (W.expandInput Y sch zR zC hc u x) * W.expandInput Y sch zR zC hc v x) =
      ∑ y, conj (u y) * v y :=
  wave_parseval _ (W.groupedColumn_orthonormal Y sch zR zC hc) u v

include hc in
theorem localCompress_adjoint : W.localCompress Y sch zR zC hc =
    Wave.read (W.groupedColumn Y sch zR zC hc) := by
  apply LinearMap.ext
  intro u
  funext y
  rw [local_lookup]
  exact Finset.sum_congr rfl fun _ _ => mul_comm _ _

include hc in
theorem localCompress_expand (v : (W.contracted Y zR zC).OpenInput (W.runs false) (W.runs true) → ℂ) :
    W.localCompress Y sch zR zC hc (W.expandInput Y sch zR zC hc v) = v := by
  rw [localCompress_adjoint]
  exact (W.groupedColumn_orthonormal Y sch zR zC hc).extract _

end Fourier.RectangleSchedule.UnitGrid.Chunks.Window
