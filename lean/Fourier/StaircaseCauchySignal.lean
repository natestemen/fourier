import Fourier.StaircaseCauchySeeds

/-!
# From sampled partner coordinates to the Cauchy signal

The layout equations are required only on occupied pairs and empty
packets. In particular, the two private misses need not reuse the
address assigned to the all-zero partner on a nonempty query.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect
variable {a : Plan} {n h g : ℕ} {X Y : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y]
    {S : Strict a X Y} {r : Route n a.d g} {s : Fmm.Offer.Selection n a.d g}
    {R C : Dictionary h a.d}
    {br : Seeds a (Option Y) n} {bl : Seeds a X n}
    {out : Seeds a (Fmm.Signal X (Option Y)) n}

structure RightOutput (S : Strict a X Y) (r : Route n a.d g) (s : Fmm.Offer.Selection n a.d g)
    (br : Seeds a (Option Y) n) (out : Seeds a (Fmm.Signal X (Option Y)) n) : Prop where
  accept : ∀ i j, let l := S.geom.location i j
    out (l,.inl (i,j)) = partner r (br (l,j)) (S.rowLabel i)
  reject : ∀ i j, let l := S.geom.location i j
    out (l,.inr (.inl (i,j))) = CliffordT.flip s.target (partner r (br (l,j)) (S.rowLabel i))
  miss : ∀ l j, Fmm.Packet.mass (S.geom.row l j) = 0 →
    out (l,.inr (.inr (.inr j))) = br (l,j)

structure LeftOutput (S : Strict a X Y) (r : Route n a.d g)
    (bl : Seeds a X n) (out : Seeds a (Fmm.Signal X (Option Y)) n) : Prop where
  accept : ∀ i j, let l := S.geom.location i j
    out (l,.inl (i,j)) = partner r (bl (l,i)) (S.colLabel j)
  miss : ∀ l i, Fmm.Packet.mass (S.geom.col l i) = 0 →
    out (l,.inr (.inr (.inl i))) = bl (l,i)

private theorem supported_pair (l : Fin a.J) (i : X) (j : Option Y)
    (live : Fmm.Packet.sample (S.geom.row l j) i ≠ 0) :
    S.geom.location i j = l ∧ Fmm.Packet.mass (S.geom.row l j) ≠ 0 := by
  constructor
  · by_contra h
    exact live (by simp [Fmm.Packet.sample,Geometry.row,h])
  · intro h
    exact live (by simp [Fmm.Packet.sample,h])

theorem right_packet (tab : Loaded S R C) (o : Origin a r R C true S.colLabel br)
    (w : RightWires a r s br) (f : RightOutput S r s br out)
    (l : Fin a.J) (j : Option Y) :
    (calibrated S s R C).toEuclideanLin
      (packet (S.rowTree (rows S r)) (br (l,j)) (S.geom.row l j)) =
      ∑ y, (S.geom.right l j y:ℂ) • ket (out (l,y)) := by
  have act : br (l,j) r.enabled = true ↔ Fmm.Packet.mass (S.geom.row l j) ≠ 0 := by
    have t := o.live (row_certified r tab) (l,j)
    rw [row_agree o _ _ (erase_id _ (o.blank _))] at t
    exact t
  simp only [packet,map_add,map_sum,map_smul,Fintype.sum_sum_type,Fintype.sum_prod_type,
    Geometry.right,apply_ite Complex.ofReal,Complex.ofReal_zero,ite_smul,zero_smul,
    Finset.sum_ite_eq',Finset.mem_univ,↓reduceIte,Finset.sum_const_zero,zero_add]
  rw [← add_assoc,← Finset.sum_add_distrib]
  congr 1
  · apply Finset.sum_congr rfl
    intro i _
    by_cases e : Fmm.Packet.sample (S.geom.row l j) i = 0
    · simp [e]
    obtain ⟨slot,live⟩ := supported_pair l i j e
    have y := right_fields o w (l,j) i (act.mpr live) slot
    have good : out (l,.inl (i,j)) = partner r (br (l,j)) (S.rowLabel i) := by
      rw [← slot]; exact f.accept i j
    have bad : out (l,.inr (.inl (i,j))) =
        CliffordT.flip s.target (partner r (br (l,j)) (S.rowLabel i)) := by
      rw [← slot]; exact f.reject i j
    rw [good,bad]
    change _ • (calibrated S s R C).toEuclideanLin
      (ket (partner r (br (l,j)) (S.rowLabel i))) = _
    rw [calibrated_hit s tab y.1 y.2,smul_add,smul_smul,smul_smul,
      Complex.ofReal_mul,Complex.ofReal_mul]
  · by_cases e : Fmm.Packet.mass (S.geom.row l j) = 0
    · have disabled : (s.fields (br (l,j))).enabled = false := by
        change br (l,j) s.enabled = false
        rw [w.active]
        exact Bool.eq_false_iff.mpr (fun h => (act.mp h) e)
      rw [calibrated_off S s R C _ disabled,f.miss l j e]
    · simp [Fmm.Packet.miss,e]

theorem left_packet (R C : Dictionary h a.d)
    (w : LeftWires a r s bl) (f : LeftOutput S r bl out)
    (l : Fin a.J) (i : X) :
    (calibrated S s R C).toEuclideanLin
      (packet (S.colTree (cols S r)) (bl (l,i)) (S.geom.col l i)) =
      ∑ y, (S.geom.left l i y:ℂ) • ket (out (l,y)) := by
  simp only [packet,map_add,map_sum,map_smul,Fintype.sum_sum_type,Fintype.sum_prod_type,
    Geometry.left,apply_ite Complex.ofReal,Complex.ofReal_zero,ite_smul,zero_smul,
    Finset.sum_ite_irrel,Finset.sum_ite_eq',Finset.mem_univ,↓reduceIte,Finset.sum_const_zero,
    zero_add,add_zero]
  congr 1
  · apply Finset.sum_congr rfl
    intro j _
    change _ • (calibrated S s R C).toEuclideanLin
      (ket (fill r.partner (bl (l,i)) (S.colLabel j))) = _
    rw [calibrated_off S s R C _ (w.disabled_at _ _)]
    by_cases e : S.geom.location i j = l
    · rw [← e,f.accept i j]
      rfl
    · simp [Fmm.Packet.sample,Geometry.col,e]
  · by_cases e : Fmm.Packet.mass (S.geom.col l i) = 0
    · rw [calibrated_off S s R C _ (w.off (l,i)),f.miss l i e]
    · simp [Fmm.Packet.miss,e]

end Fourier.Staircase.Cauchy
