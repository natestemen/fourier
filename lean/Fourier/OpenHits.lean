import Fourier.OpenRegister
import Fourier.PrimarySlotRanks

/-!
# Direct recovery of the matching bits

A two-dimensional prefix count of physical mask images gives the
current seam rank at every vertex. Mixed differences of adjacent
ranks are exactly the original Boolean matching table. The decoding
uses no intermediate tableau or choice of column continuation.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry
open Contents Young UnitGrid Young.Cut.Panel Edge
variable {g : Geometry} {m k n i j u r q : ℕ} (s : g.Opposite r q)

def boxCount (g : Geometry) (b : Young.Cut.Mask m k) (i j : ℕ) : ℕ :=
  ∑ t ∈ Finset.range (g.rank j), if wire b t < rowRank g i then 1 else 0

def stripCount (g : Geometry) (b : Young.Cut.Mask m k) (i j : ℕ) : ℕ :=
  g.boxCount b (i+1) j - g.boxCount b i j

private theorem permute_sum {N : ℕ} (p : GroupN m) (h : m ≤ N) (f : ℕ → ℕ) :
    (∑ t ∈ Finset.range N, f (image p t)) = ∑ t ∈ Finset.range N, f t := by
  have image_lt' (z : GroupN m) (t : ℕ) (ht : t < N) : image z t < N := by
    by_cases low : t < m
    · exact (image_lt z low).trans_le h
    rw [image_ge _ (by omega)]
    exact ht
  refine Finset.sum_bij (fun t _ => image p t) (fun t ht =>
    Finset.mem_range.mpr (image_lt' p t (Finset.mem_range.mp ht)))
    (fun _ _ _ _ eq => image_injective _ eq) ?_ (fun _ _ => rfl)
  intro t ht
  exact ⟨image p⁻¹ t,Finset.mem_range.mpr (image_lt' p⁻¹ t (Finset.mem_range.mp ht)),
    by change image p (image p⁻¹ t) = t; rw [← image_mul,mul_inv_cancel,image_id]; rfl⟩

theorem box_join (hj : j < q) (hu : j < u) (i : ℕ)
    (c : g.Pending q (j+1)) (a : g.Slots j) :
    g.boxCount (g.joinMask hj (c,a)) i u = g.boxCount c i u := by
  have e : wire (g.joinMask hj (c,a)) = wire c ∘ wire a := wire_join _ _ _
  simp only [boxCount,e,Function.comp_apply]
  exact permute_sum (Young.Cut.base a) (g.rank_mono hu)
    (fun t => if wire c t < rowRank g i then 1 else 0)

theorem box_level (x : g.Seam r q j) (hj : j ≤ q) (b : g.Pending q j)
    (nz : future s hj x b ≠ 0) (hi : i ≤ r) : g.boxCount b i j = x.level i := by
  have bound : x.level i ≤ g.rank j := (x.level_mono hj hi le_rfl).trans_eq x.level_top
  have aux (t : ℕ) (ht : t ∈ Finset.range (g.rank j)) :
      (if wire b t < rowRank g i then 1 else 0 : ℕ) =
      if t < x.level i then 1 else 0 :=
    if_congr (future_test s x hj hi b nz _ (Finset.mem_range.mp ht)) rfl rfl
  rw [boxCount,Finset.sum_congr rfl aux,← Finset.sum_filter]
  have h : (Finset.range (g.rank j)).filter (· < x.level i) = Finset.range (x.level i) := by
    ext t
    simp only [Finset.mem_filter,Finset.mem_range]
    omega
  simp [h]

theorem strip_join (hj : j < q) (hu : j < u) (i : ℕ)
    (c : g.Pending q (j+1)) (a : g.Slots j) :
    g.stripCount (g.joinMask hj (c,a)) i u = g.stripCount c i u := by
  rw [stripCount,box_join _ hu,box_join _ hu,stripCount]

theorem current_hit (x : g.Seam r q j) (hj : j < q) (b : g.Pending q j)
    (nz : future s hj.le x b ≠ 0) (hi : i < r) :
    booked x.bits (i,j) = g.stripCount b i (j+1) - g.stripCount b i j := by
  let X := g.openSeam r hj x
  have hb : booked x.bits (i,j) = booked X.bits (i,j) := by
    have t : (i,j) ∈ column r j ++ remainingColumns r q (j+1) :=
      List.mem_append_left _ (mem_column.mpr ⟨hi,rfl⟩)
    rw [booked,booked,dif_pos t,dif_pos ((remaining_step r hj).symm ▸ t)]
    rw [show X.bits ⟨(i,j),t⟩ = _ from openSeam_bits x hj _ t]
  have old : g.stripCount b i j = X.oldLength i := by
    rw [stripCount,box_level s x hj.le b nz hi,box_level s x hj.le b nz hi.le]
    unfold X ColumnStart.oldLength
    rw [x.row_shapes hj]
    rfl
  have active : g.stripCount b i (j+1) = X.active i := by
    obtain ⟨⟨c,a⟩,rfl⟩ := (g.joinMask hj).surjective b
    rw [future_first] at nz
    rw [strip_join hj (Nat.lt_succ_self _),stripCount,
      box_level s _ hj c (left_ne_zero_of_mul nz) hi,
      box_level s _ hj c (left_ne_zero_of_mul nz) hi.le,
      Seam.level_next s _ _ hi,Seam.level_next s _ _ hi.le,
      ColumnStart.count,Nat.add_sub_cancel_left]
  rw [hb,old,active,X.active_eq hi,Nat.add_sub_cancel_left]

theorem future_hit {j : ℕ} (x : g.Seam r q j) (b : g.Pending q j)
    (hi : i < r) (hu : u < q) (hj : j ≤ u)
    (nz : future s (hj.trans hu.le) x b ≠ 0) :
    booked x.bits (i,u) = g.stripCount b i (u+1) - g.stripCount b i u := by
  rcases hj.eq_or_lt with h|lt
  · subst u
    exact current_hit s x hu b nz hi
  have le := lt.trans hu
  obtain ⟨⟨c,a⟩,rfl⟩ := (g.joinMask le).surjective b
  rw [future_first] at nz
  rw [strip_join le (lt.trans_le (Nat.le_succ _)),strip_join le lt,
    ← future_hit (j := j+1) (following s le x) c hi hu lt (left_ne_zero_of_mul nz)]
  have t : (i,u) ∈ remainingColumns r q (j+1) :=
    List.mem_flatMap.mpr ⟨u,by simp only [List.mem_range'_1];omega,mem_column.mpr ⟨hi,rfl⟩⟩
  have h := List.mem_append_right (column r j) t
  rw [booked,booked,dif_pos t,dif_pos ((remaining_step r le).symm ▸ h),
    ← (following_unchanged s le x).bits ⟨_,t⟩,openSeam_bits]
termination_by u-j
decreasing_by omega

theorem future_bits {j : ℕ} {x y : g.Seam r q j} (hj : j ≤ q) (b : g.Pending q j)
    (hx : future s hj x b ≠ 0) (hy : future s hj y b ≠ 0) : x.bits = y.bits := by
  funext t
  obtain ⟨⟨i,u⟩,ht⟩ := t
  obtain ⟨v,hv,e⟩ := List.mem_flatMap.mp ht
  obtain ⟨hi,rfl⟩ := mem_column.mp e
  simp only [List.mem_range'_1] at hv
  have hu : u < q := by omega
  have he := (future_hit s x b hi hu hv.1 hx).trans (future_hit s y b hi hu hv.1 hy).symm
  rw [booked,booked,dif_pos ht,dif_pos ht] at he
  split_ifs at he <;> simp_all

namespace Inbound
variable (x : g.OpenInput r q)

theorem read_bit (b : g.Pending q 0) (nz : assignment s x b ≠ 0) (hi : i < r) (hj : j < q) :
    booked x.bits (i,j) = g.stripCount b i (j+1) - g.stripCount b i j := by
  have he := future_hit s (g.firstSeam r q x) b hi hj (Nat.zero_le _) ((raw_live s x b).mpr nz)
  have h : (i,j) ∈ cells r q := mem_cells.mpr ⟨hi,hj⟩
  have h' : (i,j) ∈ remainingColumns r q 0 :=
    List.mem_flatMap.mpr ⟨j,by simp [hj],mem_column.mpr ⟨hi,rfl⟩⟩
  rw [← he,booked,booked,dif_pos h,dif_pos h',firstSeam,transport_bits]

theorem common_bits {y : g.OpenInput r q} (b : g.Pending q 0)
    (hx : assignment s x b ≠ 0) (hy : assignment s y b ≠ 0) : x.bits = y.bits := by
  funext t
  obtain ⟨⟨i,j⟩,ht⟩ := t
  obtain ⟨hi,hj⟩ := mem_cells.mp ht
  have he := (read_bit s x b hx hi hj).trans (read_bit s y b hy hi hj).symm
  rw [booked,booked,dif_pos ht,dif_pos ht] at he
  split_ifs at he <;> simp_all

end Inbound
end Fourier.RectangleSchedule.Geometry
