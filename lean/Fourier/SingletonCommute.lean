import Fourier.SingletonSpectator

/-!
# Exterior-cell intertwining on actual geometric cut registers

The two orders agree entry by entry. Their unique intermediate labels
keep the same pending hit, exterior endpoints and local weight, even
when the exterior column is matched into the band. The equality extends
to arbitrary segments of disjoint crossings and to their inverses.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.BandKernel
open Edge Geometry Function

variable {g : Geometry} {c : Cell} {cs ds : List Cell} {a b : Frontier} {r q k : ℕ}
    {D : BandKernel} {fresh : c ∉ cs}

theorem step_iff (fresh : c ∉ cs) (hk : k+1 = vertex r c)
    (x : g.Cut a (c::cs)) (y : g.Cut b cs) :
    Unchanged r [c] (ds := cs) x y ↔ Step fresh k x y := by
  constructor
  · intro e
    exact ⟨funext e.bits,fun i hi => e.shape i (by simp [← hk,hi])⟩
  · intro e
    exact ⟨congrFun e.tail,fun i hi => e.rest i (hk.symm ▸ hi c List.mem_cons_self)⟩

theorem one_kernel (fresh : c ∉ cs) (hk : k+1 = vertex r c)
    (x : g.Cut a (c::cs)) (y : g.Cut b cs) :
    kernel r [c] (ds := cs) x y = if Step fresh k x y then faceEntry r x y c else 0 := by
  simp only [kernel,step_iff fresh hk,List.map_cons,List.map_nil,List.prod_cons,
    List.prod_nil,mul_one]
  split_ifs <;> rfl

theorem same_face (far : D.Away c (k+1)) (hk : k+1 = vertex r c)
    (fresh : c ∉ cs) {x z : g.Cut a (c::cs)} {w y : g.Cut b cs}
    (h : D.Agree x z) (l : D.Agree w y) : faceEntry r z y c = faceEntry r x w c := by
  have he := ((Mark.split fresh far.fixed).mp h.marks).1
  simp only [faceEntry,face,width,← hk,Nat.add_sub_cancel,booked_at fresh,he,
    h.shape k far.adjacent.1,h.shape (k+1) far.adjacent.2.1,
    l.shape (k+1) far.adjacent.2.1,l.shape (k+2) far.adjacent.2.2]

theorem coeff_ne {x y : g.Cut a cs} (h : D.coeff y x ≠ 0) : D.Agree x y := by
  by_contra e
  simp [coeff,e] at h

theorem kernel_ne (fresh : c ∉ cs) (hk : k+1 = vertex r c)
    {x : g.Cut a (c::cs)} {y : g.Cut b cs} (h : kernel r [c] (ds := cs) x y ≠ 0) :
    Step fresh k x y := by
  by_contra e
  rw [one_kernel fresh hk,if_neg e] at h
  contradiction

theorem diamond (sw : SwapAt c a b k)
    (opp : g.sign (row c.1) = DiagramWindow.dualSign (g.sign (col c.2)))
    (fresh : c ∉ cs) (far : D.Away c (k+1)) (hk : k+1 = vertex r c)
    (x : g.Cut a (c::cs)) (y : g.Cut b cs) :
    (∑ z : g.Cut a (c::cs), kernel r [c] (ds := cs) z y * D.coeff z x) =
      ∑ w : g.Cut b cs, D.coeff y w * kernel r [c] (ds := cs) x w := by
  by_cases h : D.Compatible fresh k x y
  · obtain ⟨z,hz,sz⟩ := h.left sw opp far
    obtain ⟨w,sw',hw⟩ := h.right sw opp far
    rw [Fintype.sum_eq_single z,Fintype.sum_eq_single w]
    · rw [one_kernel fresh hk,one_kernel fresh hk,if_pos sz,if_pos sw',
        coeff,coeff,if_pos hz,if_pos hw,far.view sz.rest,far.view sw'.rest,
        same_face far hk fresh hz hw,mul_comm]
    · intro w' ne
      exact by_contra fun hn => ne (right_unique far (kernel_ne fresh hk (right_ne_zero_of_mul hn))
        (coeff_ne (left_ne_zero_of_mul hn)) sw' hw)
    · intro z' ne
      exact by_contra fun hn => ne (left_unique far (coeff_ne (right_ne_zero_of_mul hn))
        (kernel_ne fresh hk (left_ne_zero_of_mul hn)) hz sz)
  · trans 0
    · apply Finset.sum_eq_zero
      exact fun _ _ => by_contra fun hn => h (Compatible.of_left
        (coeff_ne (right_ne_zero_of_mul hn)) (kernel_ne fresh hk (left_ne_zero_of_mul hn)) far)
    · symm
      apply Finset.sum_eq_zero
      exact fun _ _ => by_contra fun hn => h (Compatible.of_right
        (kernel_ne fresh hk (right_ne_zero_of_mul hn)) (coeff_ne (left_ne_zero_of_mul hn)))

private theorem sum_entries {I J : Type} [Fintype I]
    (L : (I → ℂ) →ₗ[ℂ] (J → ℂ)) (v : I → ℂ) (j : J) :
    L v j = ∑ i, L (Pi.single i 1) j * v i := by
  have e : ∑ i, v i • (Pi.single i 1 : I → ℂ) = v := by
    ext i
    simp [Finset.sum_apply,Pi.single_apply]
  conv_lhs => rw [← e,map_sum,Finset.sum_apply]
  simp only [map_smul,Pi.smul_apply,smul_eq_mul,mul_comm]

theorem commute_cell (signs : g.Opposite r q) (av : Ready r q a (c::cs))
    (adj : Adjacent r c a b) (far : D.Away c (vertex r c)) (v : g.Cut a (c::cs) → ℂ) :
    (splits signs av adj).layer (D.act v) =
      D.act ((splits signs av adj).layer v) := by
  let L := (splits signs av adj).layer
  have ent (x : g.Cut a (c::cs)) (y : g.Cut b cs) :
      L (Pi.single x 1) y = kernel r [c] (ds := cs) x y :=
    segment_entry signs (.cons av adj (.nil b) : Segment r q cs a [c] b) (by simp) x y
  have hk := Nat.sub_add_cancel adj.positions.1
  have h := diamond (av.swapAt adj) (signs _ av.fresh.1 _ av.fresh.2.1)
    av.fresh.2.2 (hk.symm ▸ far) hk
  funext y
  change L (D.act v) y = ∑ w : g.Cut b cs, D.coeff y w * L v w
  rw [sum_entries L (D.act v)]
  simp only [act,sum_entries L v,ent,Finset.mul_sum,← mul_assoc]
  rw [Finset.sum_comm]
  conv_rhs => rw [Finset.sum_comm]
  apply Finset.sum_congr rfl
  intro x _
  rw [← Finset.sum_mul,← Finset.sum_mul,h x y]

theorem commute_segment (signs : g.Opposite r q) (p : Segment r q ds a cs b)
    (far : ∀ c ∈ cs, D.Away c (vertex r c)) (v : g.Cut a (cs ++ ds) → ℂ) :
    p.product (compressed (splits signs)) (D.act v) =
      D.act (p.product (compressed (splits signs)) v) := by
  induction p with
  | nil => rfl
  | @cons a b d c cs av adj p ih =>
    rw [Segment.product,LinearMap.comp_apply,LinearMap.comp_apply]
    change p.product _ ((splits signs av adj).layer (D.act v)) = _
    rw [commute_cell signs av adj (far _ List.mem_cons_self),ih (fun t ht => far t
      (List.mem_cons_of_mem c ht))]
    rfl

theorem commute_back (signs : g.Opposite r q) (av : Ready r q a (c::cs))
    (adj : Adjacent r c a b) (far : D.Away c (vertex r c)) (v : g.Cut b cs → ℂ) :
    (splits signs av adj).back (D.act v) =
      D.act ((splits signs av adj).back v) := by
  let z := splits signs av adj
  have h := commute_cell signs av adj far (z.back v)
  change z.layer (D.act (z.back v)) = D.act (z.layer (z.back v)) at h
  rw [z.right_inverse] at h
  exact (congrArg z.back h.symm).trans (z.left_inverse _)

end Fourier.RectangleSchedule.UnitGrid.BandKernel
