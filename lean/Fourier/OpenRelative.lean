import Fourier.OpenData

/-!
# The relative permutation of two matching assignments

If two deletion registers coincide then the old cardinality is forced.
Removing their common endpoint masks leaves just a permutation of the
old column names. All other slots must agree. This permutation is
unique and can be read by composing the two physical routing maps.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Young
variable {n m k d l : ℕ}

theorem image_surjective (p : GroupN n) : Function.Surjective (image p) := by
  intro i
  refine ⟨image p⁻¹ i,?_⟩
  rw [← image_mul,mul_inv_cancel,image_id];rfl

theorem wire_cancel {f g : ℕ → ℕ} (b : Young.Cut.Mask m d)
    (eq : f ∘ wire b = g ∘ wire b) : f = g := by
  funext i
  obtain ⟨a,rfl⟩ := image_surjective (Young.Cut.base b) i
  exact congrFun eq a

theorem wire_rename (a : Young.Cut.Mask m k) {p : GroupN (m+k)}
    (hp : Young.Cut.Tail m k p) : wire (Young.Cut.rename p a) = wire a ∘ image p := by
  rw [wire,Young.Cut.base_rename hp]
  exact funext fun _ => image_mul _ _ _

theorem frame_position {f : ℕ → ℕ} (fr : Frame m n l (l+d) f)
    (a : Young.Cut.Mask m (n-m)) (size : m + (n-m) = n) (i : ℕ) (hi : i < l) :
    (wire a ∘ f) i < n ↔ i < m := by
  simp only [Function.comp_apply,wire]
  by_cases lo : i < m
  · rw [fr.fixed _ lo]
    exact iff_of_true ((image_lt _ (by omega)).trans_eq size) lo
  have h := fr.placed i (by omega) hi
  rw [image_ge _ (size.le.trans h.1)]
  exact iff_of_false (by omega) lo

end Fourier.RectangleSchedule.UnitGrid

namespace Fourier.RectangleSchedule.Geometry.Packet
open UnitGrid Contents Young Young.StripSeed Young.SignedInduction
variable {L R K D : YoungDiagram} {d : ℕ}
  (u : Packet L R K d) (v : Packet L R D d)
  (T T' : Fill R) (Q : Fill K) (Q' : Fill D)

theorem force_size {b c : Full L d} (hb : u.assign b ≠ 0) (hc : v.assign c ≠ 0)
    {a : Old K R} {z : Old D R} (eq : wire a ∘ wire b = wire z ∘ wire c) :
    K.card = D.card := by
  have he (i : ℕ) (hi : i < L.card) : i < K.card ↔ i < D.card := by
    rw [← frame_position (u.support b hb) a u.size.symm i hi,
        ← frame_position (v.support c hc) z v.size.symm i hi,eq]
  have := u.rowBound
  have := v.rowBound
  rcases lt_trichotomy K.card D.card with lt|eq'|gt
  · exact ((he _ (lt.trans_le v.rowBound)).mpr lt).false.elim
  · exact eq'
  · exact ((he _ (gt.trans_le u.rowBound)).mp gt).false.elim

theorem force_shape {b c : Full L d} (hb : u.assign b ≠ 0) (hc : v.assign c ≠ 0)
    {a : Old K R} {z : Old D R} (eq : wire a ∘ wire b = wire z ∘ wire c)
    {P : Fill L} (ha : u.before T Q a P ≠ 0) (hz : v.before T' Q' z P ≠ 0) : K = D := by
  have e := force_size u v hb hc eq
  obtain ⟨Y,hy⟩ := u.before_based T Q a P ha
  obtain ⟨Z,hz⟩ := v.before_based T' Q' z P hz
  have y : path P K.card = K := by rw [path_at P u.rowBound,take_eq _ _ _ hy]
  have z : path P D.card = D := by rw [path_at P v.rowBound,take_eq _ _ _ hz]
  rw [e] at y
  exact y.symm.trans z

abbrev RelativePerm (K R : YoungDiagram) := GroupN (K.card + (R.card-K.card))

/-- Equality on all names, including the old prefix and every hit. -/
def Relative (K R : YoungDiagram) (b c : Full L d) (p : RelativePerm K R) : Prop :=
  Young.Cut.Tail K.card (R.card-K.card) p ∧ wire b = image p ∘ wire c

theorem Relative.unique {b c : Full L d} {p p' : RelativePerm K R}
    (hp : Relative K R b c p) (hp' : Relative K R b c p') : p = p' :=
  image_inj _ (wire_cancel c (hp.2.symm.trans hp'.2))

theorem Relative.recover {b c : Full L d} {p : RelativePerm K R}
    (hp : Relative K R b c p) (i : ℕ) :
    image p i = wire b (image (Young.Cut.base c)⁻¹ i) := by
  rw [hp.2,Function.comp_apply,wire,← image_mul,mul_inv_cancel,image_id]
  rfl

theorem Relative.join_iff {b c : Full L d} {p : RelativePerm K R}
    (hp : Relative K R b c p) (a z : Old K R) :
    wire a ∘ wire b = wire z ∘ wire c ↔ Young.Cut.rename p a = z := by
  rw [hp.2,← Function.comp_assoc,← wire_rename _ hp.1]
  exact ⟨fun h => wire_injective _ _ (wire_cancel c h),fun h => by rw [h]⟩


variable (w : Packet L R K d)

theorem relative_of_join {b c : Full L d} (hb : u.assign b ≠ 0) (hc : w.assign c ≠ 0)
    {a z : Old K R} (eq : wire a ∘ wire b = wire z ∘ wire c) :
    ∃ p, Relative K R b c p := by
  let p := (Young.Cut.base a)⁻¹ * Young.Cut.base z
  have e : wire b = image p ∘ wire c := by
    funext i
    apply image_injective (Young.Cut.base a)
    rw [Function.comp_apply,← image_mul,show Young.Cut.base a * p = Young.Cut.base z by
      rw [show p = _ from rfl];exact mul_inv_cancel_left _ _]
    exact congrFun eq i
  refine ⟨p,?_,e⟩
  intro t
  have h := congrFun e t.val
  rw [Function.comp_apply,(u.support _ hb).fixed _ t.isLt,(w.support _ hc).fixed _ t.isLt] at h
  exact Fin.ext ((image_at p (t.castAdd (R.card-K.card))).symm.trans h.symm)

theorem higher_zero {b c : Full L d} (hb : u.assign b ≠ 0) (hc : v.assign c ≠ 0)
    (ne : K ≠ D) (P : Fill L) (a : Old K R) (z : Old D R) :
    conj (u.before T Q a P) *
      (if wire z ∘ wire c = wire a ∘ wire b then v.before T' Q' z P else 0) = 0 := by
  split
  · rename_i eq
    by_cases ha : u.before T Q a P = 0
    · rw [ha,map_zero,zero_mul]
    have hz : v.before T' Q' z P = 0 := of_not_not fun nz =>
      ne (force_shape u v T T' Q Q' hb hc eq.symm ha nz)
    rw [hz,mul_zero]
  · rw [mul_zero]

theorem inverse_lift (a : Old K R) (V : Fill K) :
    u.inverse T Q a V =
      ∑ S : Fill R, u.col Q S * Young.Cut.half u.size Q T S a V := by
  let B : Shape R.card := ⟨R,rfl⟩
  let z := fun S : Fill R => (Pi.single (⟨B,T,S⟩ : Label R.card) 1 : Label R.card → ℂ)
  have split : u.top T Q = ∑ S, u.col Q S • z S := by
    funext l
    obtain ⟨A,P,Z⟩ := l
    by_cases he : A = B
    · subst A
      simp [top,paired,pairedAt,z,Finset.sum_apply,singleRoot_eq,Pi.single_apply,B,
        ite_mul,mul_ite,ite_and]
    · simp [top,paired,pairedAt,show A ≠ (⟨R,rfl⟩ : Shape R.card) from he,z,he,
        Finset.sum_apply]
  rw [inverse,split,Young.Cut.reverseAt_sum]
  simp only [Young.Cut.half,z,B,Finset.sum_apply,Pi.smul_apply,smul_eq_mul]

private theorem reverse_after {m k n : ℕ} (e : n = m+k) {p : GroupN (m+k)}
    (hp : Young.Cut.Tail m k p) (z : Label n → ℂ) (a : Young.Cut.Mask m k) :
    Young.Cut.reverseAt e z (Young.Cut.rename p a) =
      Young.Cut.reverseAt e (Young.Cut.right (Stream.recast e.symm p) z) a := by
  subst n
  exact Young.Cut.reverse_right hp z a


theorem inverse_adjoint (z : Label R.card → ℂ) :
    (∑ a, ∑ V, conj (u.inverse T Q a V) * Young.Cut.reverseAt u.size z a ⟨_,V,Q⟩) =
      ∑ S : Fill R, conj (u.col Q S) * z ⟨_,T,S⟩ := by
  let f := fun S : Fill R => fun a : Old K R => fun V : Fill K =>
    conj (Young.Cut.half u.size Q T S a V) * Young.Cut.reverseAt u.size z a ⟨_,V,Q⟩
  calc
    _ = ∑ S, conj (u.col Q S) * ∑ a, ∑ V, f S a V := by
      simp only [inverse_lift,map_sum,map_mul,Finset.sum_mul,mul_assoc]
      conv_rhs => simp only [Finset.mul_sum];rw [Finset.sum_comm]
      exact Finset.sum_congr rfl fun _ _ => Finset.sum_comm
    _ = _ := by
      refine Finset.sum_congr rfl fun S _ => ?_
      by_cases h : u.col Q S = 0
      · simp [h]
      exact congrArg (_ * ·) (Young.Cut.half_cancel u.size Q T S (u.based _ _ h) z)

def transfer (p : RelativePerm K R) :=
  Young.Cut.Panel.acts (⟨R,rfl⟩ : Shape R.card) (Stream.recast u.size.symm p) (u.col Q)

/-- With the two assignment maps fixed, the only surviving action on
the old column is the permutation of its own names. -/
theorem inverse_relative {p : RelativePerm K R} (hp : Young.Cut.Tail _ _ p) :
    (∑ a, ∑ V, conj (u.inverse T Q a V) * w.inverse T' Q (Young.Cut.rename p a) V) =
      (if T = T' then 1 else 0) * ∑ S, conj (u.col Q S) * w.transfer Q p S := by
  unfold inverse
  simp_rw [reverse_after _ hp]
  have h := u.inverse_adjoint T Q
    (Young.Cut.right (Stream.recast w.size.symm p) (w.top T' Q))
  unfold inverse at h
  rw [h,Finset.mul_sum]
  apply Finset.sum_congr rfl
  intro S _
  simp only [Young.Cut.right,top,paired,paired_apply,singleRoot_eq,transfer,
    Young.Cut.Panel.acts,Finset.mul_sum]
  exact Finset.sum_congr rfl fun Z _ => by ring

end Fourier.RectangleSchedule.Geometry.Packet
