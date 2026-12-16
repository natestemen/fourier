import Fourier.PrimaryBind

/-!
# Exact decomposition of an exchanged open input

Each term acts on its active skew row only. Taking an inner product with
a second packet erases the earlier physical column, independently of its
filling and of the filling chosen on the other side.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.Packet
open UnitGrid Young Young.Cut Young.Cut.Panel Contents Carrier.Circuit
variable {L R K D : YoungDiagram} {d : ℕ} (u : Packet L R K d)
  (P : Plan (L.card+d)) (lo : R.card ≤ P.a) (T : Fill R) (Q : Fill K)

theorem physical_shift (c : Full L d) :
    young (⟨L,rfl⟩ : Shape L.card) (Young.Cut.rank P.perm c) (u.physical T Q c) =
      ∑ b : u.Support, u.assign b.val • (u.shifted P lo b).physical T Q (move P.perm c) := by
  have eq : u.physical T Q c =
      ∑ b : u.Support, u.assign b.val •
        ∑ a, if u.joined b a = c then u.before T Q a else 0 := by
    funext Y
    simp only [physical_joined,Finset.sum_apply,Pi.smul_apply,smul_eq_mul,ite_apply,Pi.zero_apply]
  rw [eq,map_sum]
  apply Finset.sum_congr rfl
  intro b _
  rw [map_smul,map_sum]
  apply congrArg (u.assign b.val • ·)
  funext Y
  rw [Finset.sum_apply,physical]
  refine Finset.sum_congr rfl fun a _ => ?_
  have inj : Function.Injective (@move L.card d P.perm) :=
    Function.LeftInverse.injective (g := move P.perm⁻¹) fun _ => (undo _ _).1
  have delta : (u.shifted P lo b).send a (move P.perm c) =
      if u.joined b a = c then 1 else 0 := by
    change (Pi.single (move P.perm (u.joined b a)) 1 : Full L d → ℂ) (move P.perm c) = _
    simp only [Pi.single_apply,inj.eq_iff,eq_comm (a := c)]
  rw [delta]
  by_cases e : u.joined b a = c
  · subst c
    rw [if_pos rfl,if_pos rfl,one_mul,Plan.rank_action,u.plan_at P lo,shifted_before]
  · rw [if_neg e,if_neg e,map_zero,zero_mul];rfl

theorem action_shift (U : Fill L) :
    Young.Cut.action P.perm (u.ket T U) =
      ∑ b : u.Support, u.assign b.val • (u.shifted P lo b).ket T U := by
  funext c l
  obtain ⟨b,rfl⟩ : ∃ b, move P.perm b = c := ⟨move P.perm⁻¹ c,by
    simpa only [inv_inv] using (undo P.perm⁻¹ c).1⟩
  rw [Young.Cut.action_at]
  obtain ⟨A,X,Y⟩ := l
  by_cases eq : A = (⟨L,rfl⟩ : Shape L.card)
  · subst A
    by_cases e : Y = U
    · subst Y
      have h := congrFun (u.physical_shift P lo T (reference _) b) X
      simpa [ket,Young.Cut.left,atRight,Finset.sum_apply,young,acts] using h
    · simp [ket,Young.Cut.left,atRight,Finset.sum_apply,e]
  · simp [ket,Young.Cut.left,atRight,Finset.sum_apply,eq]

variable (v : Packet L R D d)

def matrix := ∑ b : u.Support, u.assign b.val * conj ((u.shifted P lo b).compare v)

theorem matrix_eq (U : Fill L) (T' : Fill R) (U' : Fill L) :
    (∑ b, ∑ l, conj (v.ket T' U' b l) * Young.Cut.action P.perm (u.ket T U) b l) =
      if (T,U) = (T',U') then u.matrix P lo v else 0 := by
  rw [action_shift u P lo T]
  simp only [Finset.sum_apply,Pi.smul_apply,smul_eq_mul,Finset.mul_sum]
  conv_lhs =>
    arg 2
    ext b
    rw [Finset.sum_comm]
  rw [Finset.sum_comm,matrix]
  have h (w : Packet L R K d) (z : ℂ) :
      (∑ b, ∑ l, conj (v.ket T' U' b l) * (z * w.ket T U b l)) =
        if (T,U) = (T',U') then z * conj (w.compare v) else 0 := by
    have step := congrArg (fun x => z * conj x) (w.ket_overlap v T T' U U')
    simp only [map_sum,map_mul,starRingEnd_self_apply,Finset.mul_sum,
      apply_ite (conj : ℂ → ℂ),map_zero,mul_ite,mul_zero] at step
    refine Eq.trans (Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun l _ => ?_) step
    ring
  simp_rw [h]
  rw [Finset.sum_ite_irrel,Finset.sum_const_zero]

end Fourier.RectangleSchedule.Geometry.Packet
