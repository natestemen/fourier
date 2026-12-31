import Fourier.StaircaseEndPackets
import Fourier.StaircaseEndPrice

/-!
# Building one encoder from a segmented reduction compiler

Literal cache initialization does not spend one arithmetic operation
per blank processor wire. The only live arithmetic outputs are the
packet bits. Their number is bounded by the public shelf width.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group
open RectangleSchedule RectangleSchedule.Geometry CliffordT Strip
open Sweep Sweep.Mobile.MeetingEdge Cauchy.Cuts.Runs

variable {N p t b r q m j k c v : ℕ}
    {R : Shelf (allocation N p t b) b r q} {H : Geometry} {f : Frontier} {cs : List Cell}
    (av : Ready r q f cs) (room : Store.count H f ≤ 2*b) (matchup : H.capacity = R.full)
    (fit : Port.HandOff.count (allocation N p t b) ≤ m)
    (T : Port.Lists.Format N p t b) (L : YoungDiagram)

local notation "a" => allocation N p t b

theorem wiring (width : sizeBits b ≤ (a).d) (limit : 3*b < 2^(a).d) :
    gather (rows av room matchup width limit) m (Reserve.cache room R fit T L) := by
  intro i
  cases i using Fin.addCases with
  | left i =>
    left
    exact ⟨_,fun x => Fin.append_left _ _ _⟩
  | right i =>
    right
    change Fin (bitReserve b+R.total) at i
    cases i using Fin.addCases with
    | left i =>
      left
      refine ⟨i.castAdd _,fun x => ?_⟩
      simp only [Reserve.cache,Reserve.pack,Shelf.pack,Fin.append_right,Fin.append_left]
      rfl
    | right i =>
      right
      refine ⟨Nat.le_add_right _ _,?_⟩
      obtain ⟨⟨s,u⟩,rfl⟩ := (finSigmaFinEquiv
        (n := fun j => R.bits ((initial r q).get j))).surjective i
      simp only [Reserve.cache,Reserve.pack,Shelf.pack,Fin.append_right,Function.comp_apply]
      rw [Equiv.symm_apply_apply]
      exact column (R := R) av room matchup width limit s u

def cost (v N b : ℕ) := v*(1+4*b+6*carrier N b)*(2+sizeBits N+1)^3

variable (law : Compiler v) (pos : 0 < b) (large : b ≤ 2*N)

include av matchup law pos large in
theorem available_job :
    ∃ A : Boolean.Job (storeSize b) (m+R.width), A.size ≤ cost v N b ∧
      ∀ x, A.program.answer A.output x = Reserve.cache room R fit T L x := by
  have width : sizeBits b ≤ (a).d := (Factor.bits large).trans_eq (Nat.add_comm _ _)
  have limit : 3*b < 2^(a).d := DiagramWindow.grid_range (p := p) (r := t) large
  have nz : 0 < storeSize b := by
    apply lt_of_lt_of_le _ (show bitReserve b ≤ storeSize b from Nat.le_add_right _ _)
    rw [bitReserve]
    positivity
  have le (i : Line r q) : size R i < 2^((a).d+1) := by
    rw [pow_succ]
    have := small (R := R) limit i
    omega
  obtain ⟨A,paid,act⟩ := law (rows av room matchup width limit) nz (Nat.succ_pos _) le _
    (wiring av room matchup fit T L width limit)
  refine ⟨A,paid.trans ?_,act⟩
  rw [cost,Nat.add_sub_cancel_left]
  exact Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _
    (Nat.add_le_add (Nat.add_le_add_left (limits R) _) (Budget.record R)))

theorem cost_bound (v N b : ℕ) (p : ℕ) (large : b ≤ 2*N) :
    cost v N b ≤ 27*v*(1+(4+6*overheadRate)*b*(sizeBits N+p))*(sizeBits N+p)^3 := by
  have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
  have l := Nat.le_mul_of_pos_right (4*b) (show 0 < sizeBits N+p by omega)
  have d := carrier_size large p
  have e : 1+4*b+6*carrier N b ≤ 1+(4+6*overheadRate)*b*(sizeBits N+p) := by
    linarith only [l,d]
  exact (Nat.mul_le_mul (Nat.mul_le_mul_left _ e)
    (Nat.pow_le_pow_left (show 2+sizeBits N+1 ≤ 3*(sizeBits N+p) by omega) 3)).trans_eq (by ring)

end Fourier.Staircase.Profile.EdgeScan.Group
