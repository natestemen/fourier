import Fourier.OpenOldWords

/-!
# The incoming packet at fixed outer shapes

Each packet consists of two old skew amplitudes and its signed
assignment on the physical matching slots. The intermediate valley is
a genuine diagram. Its fill is only an auxiliary choice.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Young Young.StripSeed UnitGrid

structure Packet (L R K : YoungDiagram) (d : ℕ) where
  rowBound : K.card ≤ L.card
  colBound : K.card ≤ R.card
  row : Fill L → ℂ
  independent : ∀ P Q, (∀ i : Fin L.card, K.card ≤ i.val → P.box i = Q.box i) → row P = row Q
  col : Fill K → Fill R → ℂ
  based : ∀ Q S, col Q S ≠ 0 → Extends Q S
  send : Young.Cut.Mask K.card (R.card-K.card) → Young.Cut.Mask L.card d → ℂ
  assign : Young.Cut.Mask L.card d → ℂ
  test : ∀ a (F : (ℕ → ℕ) → ℂ), (∑ b, send a b * F (wire b)) =
    ∑ c, assign c * F (wire a ∘ wire c)
  support : ∀ b, assign b ≠ 0 →
    UnitGrid.Frame K.card R.card L.card (L.card+d) (wire b)

namespace Inbound
variable {r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)

def data : Packet g.left g.right (chain x 0) (g.rest q 0) where
  rowBound := row_card x
  colBound := by have h := length x (Nat.zero_le q);omega
  row := g.rowWave (EndSpace.inputRows x) r
  independent := wave_after g (fun i hi => row_mono x hi)
  col := columnState x
  based := column_based x
  send := routing s x
  assign := assignment s x
  test := routing_test s x
  support b nz := by
    have h := assignment_frame s x b nz
    have he : g.left.card + g.rest q 0 = g.rank q := (g.rank_rest (Nat.zero_le q)).symm
    rw [he]
    exact h

end Inbound

namespace Packet
variable {L R K D : YoungDiagram} {d : ℕ}

abbrev Old (K R : YoungDiagram) := Young.Cut.Mask K.card (R.card - K.card)
abbrev Full (L : YoungDiagram) (d : ℕ) := Young.Cut.Mask L.card d

variable (u : Packet L R K d) (T : Fill R) (Q : Fill K)

include u in
theorem size : R.card = K.card + (R.card-K.card) := (Nat.add_sub_of_le u.colBound).symm

def rows (P : Fill L) := if Extends Q P then u.row P else 0

def top := paired R (singleRoot T) (u.col Q)

def inverse (a : Old K R) (V : Fill K) :=
  Young.Cut.reverseAt u.size (u.top T Q) a ⟨_,V,Q⟩

def before (a : Old K R) (P : Fill L) :=
  ∑ V, u.rows V P * u.inverse T Q a V

def physical (b : Full L d) (P : Fill L) :=
  ∑ a, u.send a b * u.before T Q a P

/-- This form can be tested on any permutation, without requiring an
arbitrary off-support function to be a legal mask. -/
def atWire (f : ℕ → ℕ) (P : Fill L) :=
  ∑ c, u.assign c * ∑ a, if wire a ∘ wire c = f then u.before T Q a P else 0

theorem physical_eq (b : Full L d) (P : Fill L) :
    u.physical T Q b P = u.atWire T Q (wire b) P := by
  unfold physical atWire
  have h (a : Old K R) : u.send a b = ∑ c, if wire a ∘ wire c = wire b then u.assign c else 0 := by
    simpa [(wire_injective _ _).eq_iff,mul_ite] using
      u.test a (fun f => if f = wire b then (1:ℂ) else 0)
  simp only [h,Finset.sum_mul,Finset.mul_sum,mul_ite,ite_mul,zero_mul,mul_zero]
  exact Finset.sum_comm

theorem physical_read (P : Fill L) (F : (ℕ → ℕ) → ℂ) :
    (∑ b, conj (u.physical T Q b P) * F (wire b)) =
      ∑ c, conj (u.assign c) * ∑ a, conj (u.before T Q a P) * F (wire a ∘ wire c) := by
  have h (a : Old K R) :
      (∑ b, conj (u.send a b) * F (wire b)) =
        ∑ c, conj (u.assign c) * F (wire a ∘ wire c) := by
    simpa only [map_sum,map_mul,starRingEnd_self_apply] using
      congrArg (conj : ℂ → ℂ) (u.test a (fun f => conj (F f)))
  simp only [physical,map_sum,map_mul,Finset.sum_mul]
  rw [Finset.sum_comm]
  conv_rhs => simp only [Finset.mul_sum];rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => ?_
  have e := congrArg (· * conj (u.before T Q a P)) (h a)
  simp only [Finset.sum_mul] at e
  convert e using 2
  all_goals ring

theorem inverse_cancel (T' S : Fill R) (ext : Extends Q S) :
    (∑ a, ∑ V, conj (Young.Cut.half u.size Q T' S a V) * u.inverse T Q a V) =
      (if T' = T then 1 else 0) * u.col Q S := by
  have h := Young.Cut.half_cancel u.size Q T' S ext (u.top T Q)
  rw [top,paired,paired_apply,singleRoot_eq] at h
  exact h


theorem rows_inner (v : Packet L R K d) (P W : Fill K) :
    (∑ Y, conj (u.rows P Y) * v.rows W Y) =
      if P = W then ∑ Y, conj (u.rows Q Y) * v.rows Q Y else 0 :=
  skew_inner u.rowBound u.row v.row u.independent v.independent P W Q

theorem before_inner (v : Packet L R K d) (T' : Fill R) (a b : Old K R) :
    (∑ P, conj (u.before T Q a P) * v.before T' Q b P) =
      (∑ P, conj (u.rows Q P) * v.rows Q P) *
        ∑ V, conj (u.inverse T Q a V) * v.inverse T' Q b V := by
  have diag (V W : Fill K) :
      (∑ P, conj (u.rows V P * u.inverse T Q a V) *
        (v.rows W P * v.inverse T' Q b W)) =
      (if V = W then ∑ P, conj (u.rows Q P) * v.rows Q P else 0) *
        (conj (u.inverse T Q a V) * v.inverse T' Q b W) := by
    rw [← u.rows_inner Q v V W,Finset.sum_mul]
    exact Finset.sum_congr rfl fun _ _ => by rw [map_mul];ring
  simp only [before,map_sum,Finset.sum_mul,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun V _ => ?_
  rw [Finset.sum_comm]
  simp_rw [diag]
  simp [ite_mul,Finset.sum_mul,mul_assoc]

theorem before_based (a : Old K R) (P : Fill L)
    (nz : u.before T Q a P ≠ 0) : ∃ V : Fill K, Extends V P := by
  obtain ⟨V,_,h⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  exact ⟨V,of_not_not fun e => left_ne_zero_of_mul h (if_neg e)⟩

end Packet

namespace Inbound
open EndSpace
variable {r q : ℕ} {g : Geometry} (s : g.Opposite r q) (x : g.OpenInput r q)

theorem entry_packet (T : Fill g.right) (U P Z : Fill g.left) (Q : Fill (chain x 0))
    (b : g.Pending q 0) :
    entry s ((T,U),x) (b,⟨_,P,Z⟩) =
      (data s x).physical T Q b P * if Z = U then 1 else 0 := by
  rw [entry_expansion s x T U P Z Q b]
  apply congrArg (· * _)
  simp only [Packet.physical,Packet.before,Finset.mul_sum]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun V _ => ?_
  change rowState x V P * (routing s x a b * core x T Q a V) =
    routing s x a b * ((if Extends V P then g.rowWave (inputRows x) r P else 0) * core x T Q a V)
  rw [rowState_eq];ring

end Inbound
end Fourier.RectangleSchedule.Geometry
