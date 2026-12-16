import Fourier.FmmAcceptance

/-!
# Normalized signals for the Cauchy walk

The sampler puts an empty block in a private failure state. Left and
right failures are orthogonal to each other as well as to both outcomes
of transduction. Thus the empty case works without dividing by any
unoccupied mass or conditioning on a successful lookup.
-/

noncomputable section
namespace Fourier.Fmm
open Real Finset FiniteExterior
open scoped Matrix

namespace Packet
variable {Z : Type*} [Fintype Z] (v : Z → ℝ)

def mass := ∑ i, v i ^ 2
def sample (i : Z) := v i / √(mass v)
def miss : ℝ := if mass v = 0 then 1 else 0

theorem total : (∑ i, sample v i ^ 2) + miss v ^ 2 = 1 := by
  have h : 0 ≤ mass v := sum_nonneg fun _ _ => sq_nonneg _
  simp only [sample,div_pow,sq_sqrt h,← sum_div,miss]
  by_cases e : mass v = 0
  · simp [e]
  · rw [if_neg e,show (∑ i, v i ^ 2) = mass v from rfl,div_self e]
    norm_num
end Packet

/-- Accepted, rejected, and left/right private empty-block states. -/
abbrev Signal (X Y : Type*) := (X × Y) ⊕ (X × Y) ⊕ X ⊕ Y

namespace Geometry
variable {p : Plan} {X Y : Type*} (G : Geometry p.d X Y)

def location (i : X) (j : Y) := Tag.wire p (G.common i j)

def row (l : Fin p.J) (j : Y) (i : X) := if G.location i j = l then G.a i else 0
def col (l : Fin p.J) (i : X) (j : Y) := if G.location i j = l then G.b j else 0

theorem loc_iff (i : X) (j : Y) (t : Tag p.d) :
    G.location i j = Tag.wire p t ↔ G.linked t i j := by
  rw [location,(Tag.wire_injective p).eq_iff]
  exact ⟨fun h => h ▸ G.common_match i j,fun h => Tag.unique (G.common_match i j) h⟩

theorem row_wire (t : Tag p.d) (j : Y) : G.row (Tag.wire p t) j = G.rowPart t j := by
  funext i
  simp only [row,rowPart,loc_iff]

theorem col_wire (t : Tag p.d) (i : X) : G.col (Tag.wire p t) i = G.colPart t i := by
  funext j
  simp only [col,colPart,loc_iff]

variable [Fintype X] [Fintype Y]

def good (i : X) (j : Y) := Tag.sign (G.common i j) * G.accept (G.common i j) i j
def bad (i : X) (j : Y) := Tag.sign (G.common i j) * √(1-G.accept (G.common i j) i j ^ 2)

variable [DecidableEq X] [DecidableEq Y]

omit [DecidableEq X] in
theorem flag_unit (orth : G.matrixᴴ * G.matrix = 1) (i : X) (j : Y) :
    G.good i j ^ 2 + G.bad i j ^ 2 = 1 := by
  have h := G.acceptance_slack orth (G.common_match i j)
  rw [good,bad,mul_pow,mul_pow,Tag.sign_sq,sq_sqrt (by linarith)]
  ring

def left (l : Fin p.J) (i : X) : Signal X Y → ℝ
  | .inl (u,v) => if u = i then Packet.sample (G.col l i) v else 0
  | .inr (.inr (.inl u)) => if u = i then Packet.miss (G.col l i) else 0
  | _ => 0

def right (l : Fin p.J) (j : Y) : Signal X Y → ℝ
  | .inl (u,v) => if v = j then Packet.sample (G.row l j) u * G.good u j else 0
  | .inr (.inl (u,v)) => if v = j then Packet.sample (G.row l j) u * G.bad u j else 0
  | .inr (.inr (.inr v)) => if v = j then Packet.miss (G.row l j) else 0
  | _ => 0

omit [DecidableEq Y] in
theorem left_norm (l : Fin p.J) (i : X) : ∑ w, G.left l i w ^ 2 = 1 := by
  simp [Fintype.sum_sum_type,Fintype.sum_prod_type,left,ite_pow,sum_ite_irrel]
  exact Packet.total (G.col l i)

omit [DecidableEq X] in
theorem right_norm (orth : G.matrixᴴ * G.matrix = 1) (l : Fin p.J) (j : Y) :
    ∑ w, G.right l j w ^ 2 = 1 := by
  simp [Fintype.sum_sum_type,Fintype.sum_prod_type,right,ite_pow]
  rw [← add_assoc,← sum_add_distrib]
  simp only [mul_pow,←mul_add,G.flag_unit orth,mul_one]
  exact Packet.total (G.row l j)

omit [DecidableEq Y] in
theorem left_dot (l : Fin p.J) (i k : X) :
    ∑ w, G.left l i w * G.left l k w = if i = k then 1 else 0 := by
  split
  · subst k; simpa only [sq] using G.left_norm l i
  · next h =>
    apply sum_eq_zero
    rintro (⟨u,v⟩|⟨u,v⟩|u|v) _
    all_goals simp only [left]; grind

omit [DecidableEq X] in
theorem right_dot (orth : G.matrixᴴ * G.matrix = 1) (l : Fin p.J) (j k : Y) :
    ∑ w, G.right l j w * G.right l k w = if j = k then 1 else 0 := by
  split
  · subst k; simpa only [sq] using G.right_norm orth l j
  · next h =>
    apply sum_eq_zero
    rintro (⟨u,v⟩|⟨u,v⟩|u|v) _
    all_goals simp only [right]; grind

theorem packet_overlap (l : Fin p.J) (i : X) (j : Y) :
    ∑ w, G.left l i w * G.right l j w =
      if G.location i j = l then scale p * G.coeff i j else 0 := by
  simp only [Fintype.sum_sum_type,Fintype.sum_prod_type,left,right,zero_mul,mul_zero,
    sum_const_zero,add_zero,ite_mul,mul_ite,sum_ite_eq',mem_univ,if_true]
  split
  · next e =>
    subst l
    unfold location
    rw [row_wire,col_wire]
    have h := G.common_match i j
    unfold Packet.sample
    rw [show G.colPart (G.common i j) i j = G.b j by rw [colPart,if_pos h],
      show G.rowPart (G.common i j) j i = G.a i by rw [rowPart,if_pos h]]
    exact G.hit_overlap h
  · next e => simp [Packet.sample,col,e]

end Geometry
end Fourier.Fmm
