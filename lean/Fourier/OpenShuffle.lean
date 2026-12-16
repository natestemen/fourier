import Fourier.OpenLookup

/-!
# Normalization of the matching register

The kernel remaining after cancellation of the old endpoint is the
chronological shuffle of the live rows and columns, multiplied by one
square root of the number of old names. This statement includes
nonempty endpoints, zero-length blocks and arbitrary signed geometry.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.SignedInduction UnitGrid DiagramWindow Edge Strip
variable {r q i j m n k : ℕ} {g : Geometry}

namespace ColumnStart
variable (x : g.ColumnStart r q j) (s : g.Opposite r q) (hj : j < q)

theorem route_one (hi : i ≤ r) : x.route hj 1 i hi = x.history hj i hi := by
  induction i with
  | zero => rfl
  | succ i ih =>
    unfold route at *
    rw [placements,history,ih (Nat.le_of_lt hi)]

theorem shuffle_one (b : Young.Cut.Mask (x.old r).card (g.capacity (col j))) :
    Law.root x.widthOld * x.shuffle s hj (emptyMask _ _) b = x.assignment s hj b := by
  have iden : Stream.recast (x.widthOld_eq hj).symm
      (Young.Cut.base (emptyMask _ _)) = 1 := by
    apply image_inj
    funext t
    rw [image_recast,base_emptyMask,image_id,image_id]
  rw [shuffle,iden,mul_div_cancel₀ _ (Law.root_ne _),place,route_one]
  rfl

private theorem rebase_factor (e : m = n) (f v : Young.Cut.Mask m k → ℂ)
    (d : ℂ) (h : ∀ b, d * f b = v b) (b : Young.Cut.Mask n k) :
    d * rebase e f b = rebase e v b := by subst n;exact h _

theorem shuffleAt_one {K R : YoungDiagram} (ek : K = x.old 0) (er : R = x.live)
    (b : g.Slots j) :
    Law.root (R.card - K.card) * x.shuffleAt s hj ek er (emptyMask _ _) b =
      rebase (x.rank_eq hj) (x.assignment s hj) b := by
  subst K R
  exact rebase_factor (x.rank_eq hj) _ _ _ (x.shuffle_one s hj) b

end ColumnStart

namespace Inbound
variable (s : g.Opposite r q) (x : g.OpenInput r q)

def scale (j : ℕ) := ∏ i ∈ Finset.Ico j q, Law.root (old x i)

theorem scale_sq : scale x 0 * scale x 0 = (multiplicity x : ℂ) := by
  rw [scale,← Finset.prod_mul_distrib,multiplicity,Nat.cast_prod,
    Fin.prod_univ_eq_prod_range (fun i => ((old x i).factorial : ℂ)), Finset.range_eq_Ico]
  exact Finset.prod_congr rfl fun _ _ => Law.root_sq _

theorem scale_conj : conj (scale x j) = scale x j := by simp [scale,Law.root]

theorem scale_ne : scale x j ≠ 0 := Finset.prod_ne_zero_iff.mpr fun _ _ => Law.root_ne _

theorem scatter_one {j : ℕ} (hj : j ≤ q) (y : g.Seam r q j) (h : Fits x y)
    (b : g.Pending q j) :
    scale x j * scatter s x y h (emptyMask _ _) b = future s hj y b := by
  rcases hj.eq_or_lt with e|lt
  · subst j
    rw [scatter,dif_neg (lt_irrefl q),future_end]
    simp [scale]
  obtain ⟨⟨c,d⟩,rfl⟩ := (g.joinMask lt).surjective b
  have head : Law.root (old x j) * atom s x lt y h (emptyMask _ _) d = firstMask s lt y d :=
    (g.openSeam r lt y).shuffleAt_one s lt (h.low lt) (h.high lt) d
  have e : scale x j = Law.root (old x j) * scale x (j+1) :=
    Finset.prod_eq_prod_Ico_succ_bot lt _
  rw [← combine_empty x lt,scatter_step,e,future_first,← head,
    ← scatter_one (j := j+1) lt _ (h.next s lt)]
  ring
termination_by q-j
decreasing_by omega

def raw := future s (Nat.zero_le q) (g.firstSeam r q x)

theorem raw_eq (b : g.Pending q 0) : scale x 0 * assignment s x b = raw s x b :=
  scatter_one s x (Nat.zero_le q) _ (initialFits x) b

theorem shuffle_formula (b : g.Pending q 0) :
    normalizedMatching s x b = scale x 0 * raw s x b := by
  rw [normalizedMatching,← scale_sq,mul_assoc,raw_eq]

end Inbound
end Fourier.RectangleSchedule.Geometry
