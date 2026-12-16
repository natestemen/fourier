import Fourier.PrimarySkew
import Fourier.PrimaryShuffle

/-!
# A packet resolved at one physical assignment

An assignment in the support composes with every earlier matching.
Resolving one such term before the stable exchange produces a packet
with the same old column vector and the exchanged skew row vector.
The earlier deletion register is absent from the cuts of this packet.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Packet
open UnitGrid Young Young.Cut Young.Cut.Panel Contents Carrier.Circuit Primary
variable {L R K : YoungDiagram} {d : ℕ} (u : Packet L R K d)

abbrev Support := { b : Full L d // u.assign b ≠ 0 }

theorem restrict_sum (f : Full L d → ℂ) :
    (∑ b, u.assign b * f b) = ∑ b : u.Support, u.assign b.val * f b.val := by
  rw [← Fintype.sum_subtype_add_sum_subtype (fun b => u.assign b ≠ 0)]
  exact (congrArg (_ + ·) (Finset.sum_eq_zero fun b _ => mul_eq_zero_of_left
    (not_not.mp b.property) _)).trans (add_zero _)

theorem join_exists (b : u.Support) (a : Old K R) :
    ∃ c : Full L d, wire c = wire a ∘ wire b.val := by
  have pick (z : Full L d) : wire a ∘ wire z = wire a ∘ wire b.val ↔ z = b.val :=
    ⟨fun h => wire_injective _ _ (funext fun i => image_injective _ (congrFun h i)),
      by rintro rfl;rfl⟩
  by_contra! off
  have h := u.test a (fun f => if f = wire a ∘ wire b.val then 1 else 0)
  simp only [pick,if_neg (off _),mul_zero,Finset.sum_const_zero,mul_ite,mul_one,
    Finset.sum_ite_eq',Finset.mem_univ,if_true] at h
  exact b.property h.symm

def joined (b : u.Support) (a : Old K R) := (u.join_exists b a).choose

theorem wire_joined (b : u.Support) (a : Old K R) :
    wire (u.joined b a) = wire a ∘ wire b.val := (u.join_exists b a).choose_spec

theorem physical_joined (T : Fill R) (Q : Fill K) (c : Full L d) (P : Fill L) :
    u.physical T Q c P =
      ∑ b : u.Support, u.assign b.val *
        ∑ a, if u.joined b a = c then u.before T Q a P else 0 := by
  rw [physical_eq,atWire,restrict_sum]
  simp only [← wire_joined,(wire_injective _ _).eq_iff]

variable (P : Plan (L.card+d)) (lo : R.card ≤ P.a) (b : u.Support)

def localPlan : Plan L.card := P.onList (slot b.val)

include lo in
theorem local_start : K.card ≤ (u.localPlan P b).a :=
  (u.support _ b.property).prior u.rowBound u.colBound lo

include lo in
theorem plan_at (a : Old K R) :
    P.onList (slot (u.joined b a)) = u.localPlan P b :=
  join_plan (u.wire_joined b a) (u.size.ge.trans lo)

include lo in
def shifted : Packet L R K d where
  rowBound := u.rowBound
  colBound := u.colBound
  row := young (⟨L,rfl⟩ : Shape L.card) (u.localPlan P b).perm u.row
  independent := Skew.exchange u.independent _ (u.local_start P lo b)
  col := u.col
  based := u.based
  assign := Pi.single (move P.perm b.val) 1
  send a := Pi.single (move P.perm (u.joined b a)) 1
  test a F := by
    have eq := join_motion (u.wire_joined b a) (u.size.ge.trans lo)
    simp [Pi.single_apply,ite_mul,eq]
  support c nz := by
    have e : c = move P.perm b.val := of_not_not fun h => nz (Pi.single_eq_of_ne h _)
    rw [e]
    exact (u.support _ b.property).move u.rowBound u.colBound lo

theorem shifted_rows (Q : Fill K) :
    (u.shifted P lo b).rows Q =
      young (⟨L,rfl⟩ : Shape L.card) (u.localPlan P b).perm (u.rows Q) :=
  (fix_action Q (Benes.width_fit _) _ (u.local_start P lo b) u.row).symm

theorem shifted_before (T : Fill R) (Q : Fill K) (a : Old K R) :
    (u.shifted P lo b).before T Q a =
      young (⟨L,rfl⟩ : Shape L.card) (u.localPlan P b).perm (u.before T Q a) := by
  funext Y
  have e (V : Fill K) : (u.shifted P lo b).inverse T Q a V = u.inverse T Q a V := rfl
  change _ = acts _ _ _ Y
  simp only [before,shifted_rows,e]
  change (∑ V, acts _ _ _ Y * _) = _
  simp only [acts,before,Finset.sum_mul,Finset.mul_sum,mul_assoc]
  rw [Finset.sum_comm]

end Fourier.RectangleSchedule.Geometry.Packet
