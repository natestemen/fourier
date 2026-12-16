import Fourier.SingletonShuffle
import Fourier.SingletonCarrierRows

/-!
# The row carrier at an arbitrary common-reach frontier

For a contiguous run of row edges, sort the two exterior shuffles in
opposite directions. This constructs the intersection with the straight
seam. Transport along these two genuine paths preserves the same local
kernel in any presentation of the pending table.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Young Strip Arbitrary BandKernel.Transport

variable {n k i j : ℕ} {a b d p q : Frontier} {cs ds es : List Cell} {s : Orientation}
    {D : BandKernel}

theorem wire_commutes (s : Orientation) (a : Frontier) (h : cs.Perm ds) (v : Space s a cs) :
    wire s a h (D.act v) = D.act (wire s a h v) :=
  (reorder D (grid s) a h).commutes v

theorem circuit_commutes (s : Orientation) (t : Route n a cs b) (nd : a.Nodup)
    (fr : (cs ++ ds).Nodup) (far : ∀ c ∈ cs, D.Away c (vertex n c))
    (v : Space s a (cs ++ ds)) : circuit s t nd fr (D.act v) = D.act (circuit s t nd fr v) := by
  let W := Classical.choice (walk t nd fr)
  have h := (along s W far).commutes v
  rw [along_eq] at h
  exact h

namespace Slots

variable {A : Slots n k} {axis : Axis} {g : GroupN k}

def LocalAt (A : Slots n k) (axis : Axis) (s : Orientation) (g : GroupN k)
    (D : BandKernel) (a : Frontier) : Prop :=
  ∀ ⦃cs⦄ (av : Reachable n a cs) v, A.anyCarrier axis s av g v = D.act v

theorem LocalAt.of_cut (av : Reachable n a cs)
    (h : ∀ v, A.anyCarrier axis s av g v = D.act v) : A.LocalAt axis s g D a := by
  intro ds bv v
  let e := av.perm bv
  obtain ⟨w,rfl⟩ := (anyCut s bv).surjective v
  rw [anyCarrier_at,anyCut_relist s av e,anyCut_relist s av e,← wire_commutes,
    ← h,anyCarrier_at]

theorem LocalAt.of_public (av : Ready n n a cs)
    (h : ∀ v, A.carrier axis s av g v = D.act v) : A.LocalAt axis s g D a :=
  LocalAt.of_cut (.of_ready av) (fun v => by rw [anyCarrier_public];exact h v)

theorem LocalAt.forward (h : A.LocalAt axis s g D a) (t : Route n a cs b)
    (far : ∀ c ∈ cs, D.Away c (vertex n c)) : A.LocalAt axis s g D b := by
  intro ds av v
  let bv := av.back t
  let U := circuit s t bv.nodup bv.distinct
  obtain ⟨w,rfl⟩ := U.surjective v
  exact (A.any_natural_route axis s bv t g w).trans
    ((congrArg U (h bv w)).trans (circuit_commutes s t bv.nodup bv.distinct far w))

theorem LocalAt.backward (h : A.LocalAt axis s g D b) (av : Reachable n b ds)
    (t : Route n a cs b) (far : ∀ c ∈ cs, D.Away c (vertex n c)) :
    A.LocalAt axis s g D a := by
  let bv := av.back t
  apply LocalAt.of_cut bv
  intro v
  apply (circuit s t bv.nodup bv.distinct).injective
  rw [← A.any_natural_route axis s bv t,h,circuit_commutes s t _ _ far]

variable (A : Slots n k) (s : Orientation) (g : GroupN k)

theorem common_row (hj : j ≤ n)
    (lo : Weave (A.offset+k) n 0 j p) (hi : Weave 0 A.offset j n q) :
    A.LocalAt .rows s g (A.rowBand s hj g).kernel
      (p ++ rowList A.offset (A.offset+k) ++ q) := by
  let m := rowList A.offset (A.offset+k)
  let e := p ++ m ++ rowList 0 A.offset ++ colList j n
  have low : Swept n (A.offset+k) n 0 j e (seam n n j) := by
    have H := lo.finish [] (m ++ rowList 0 A.offset ++ colList j n) (le_refl n) (by simp)
    have he : rowList (A.offset+k) n ++ m ++ rowList 0 A.offset = rows n := by
      rw [show m = rowList A.offset (A.offset+k) from rfl,
        rowList_join (Nat.le_add_right _ _) A.fit,
        rowList_join (Nat.zero_le _) ((Nat.le_add_right _ _).trans A.fit),rowList_zero]
    rw [List.nil_append,List.nil_append,colList_zero] at H
    simp only [e,List.append_assoc,seam,← he,colList] at H ⊢
    exact H
  have upper : Swept n 0 A.offset j n e (p ++ m ++ q) := by
    have fit := A.fit
    have len := lo.size
    have t := hi.start (p ++ m) [] (n := n) (by omega) (by simp [m,rowList];omega)
    simpa only [List.append_nil] using t
  obtain ⟨ls,l,_,hl⟩ := low
  obtain ⟨us,u,_,hu⟩ := upper
  have straight : A.LocalAt .rows s g (A.rowBand s hj g).kernel (seam n n j) :=
    LocalAt.of_public (seam_ready n hj) (A.row_straight s hj g)
  have fit := A.fit
  refine LocalAt.forward (LocalAt.backward straight (.of_ready (seam_ready n hj)) l ?_) u ?_
  · intro c hc
    have inside := hl c hc
    unfold InRect at inside
    exact ⟨image_fixed (A.rowBand s hj g).support (Or.inr inside.1),
      Or.inl (show n-c.1+c.2 < n-(A.offset+k)+j by omega)⟩
  · intro c hc
    have inside := hu c hc
    unfold InRect at inside
    exact ⟨image_fixed (A.rowBand s hj g).support (Or.inl inside.2.1),
      Or.inr (show n-A.offset+j < n-c.1+c.2 by omega)⟩

end Slots
end Fourier.RectangleSchedule.UnitGrid
