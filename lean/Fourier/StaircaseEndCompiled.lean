import Fourier.StaircaseEndCoordinates

/-!
# A uniform two-list query from unsigned word arithmetic

The query size is linear in the number of run slots and cubic in
the coordinate width. The same size bound serves the old and new
profile, either direction of traversal, and all exterior sectors.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Unsigned
open RectangleSchedule.UnitGrid.Chunks Sweep Cauchy.Cuts.Runs CliffordT CliffordT.Boolean

variable {a : FiniteExterior.Plan} {b N p t c : ℕ}

def lane (a : FiniteExterior.Plan) (side : Bool) : Source a (one a+one a) :=
  if side then Fin.castAdd (one a) else Fin.natAdd (one a)

theorem selected (sw : Bool) (z : Fin (2*b)) (x y : Bits (one a)) :
    Binary.pair b (result (lane a sw) (lane a (!sw)) b z.val (Fin.append x y)) =
      Stream.select a b sw z.val x y := by
  have l : Fin.append x y ∘ Fin.castAdd (one a) = x := funext fun _ => Fin.append_left _ _ _
  have r : Fin.append x y ∘ Fin.natAdd (one a) = y := funext fun _ => Fin.append_right _ _ _
  cases sw <;> simp only [Stream.select,result,runs,lane,Bool.not_true,Bool.not_false,
    Bool.false_eq_true,↓reduceIte,l,r]

def budget (c N p b : ℕ) := 40000*c*(Nat.sqrt (2*b)+1)*(sizeBits N+p)^3

theorem spent (c N p t b : ℕ) :
    let a := allocation N p t b
    c*(count a+count a+1)*width a^2 ≤ budget c N p b := by
  let a := allocation N p t b
  have pre : count a+count a+1 ≤ 161*a.K*(a.d+1) := by
    rw [count]
    have := a.positive
    nlinarith
  have len : a.d+1 ≤ 3*(sizeBits N+p) := by
    change 2+sizeBits N+1 ≤ _
    have h : 2 ≤ sizeBits N := Nat.le_add_right _ _
    omega
  have w : width a ≤ 9*(sizeBits N+p) := by rw [width];omega
  apply (Nat.mul_le_mul (Nat.mul_le_mul_left c (pre.trans (Nat.mul_le_mul_left _ len)))
    (Nat.pow_le_pow_left w 2)).trans
  rw [budget,show a.K = Nat.sqrt (2*b)+1 from rfl]
  apply le_trans _ (Nat.mul_le_mul_right _ (Nat.mul_le_mul_right _
    (Nat.mul_le_mul_right c (by decide : 39123 ≤ 40000))))
  exact le_of_eq (by ring)

variable (law : Compiler c) (small : b ≤ 2*N)

include law small in
theorem available (p t : ℕ) (sw : Bool) (z : Fin (2*b)) :
    let a := allocation N p t b
    ∃ A : Job (one a+one a) (LocalRows.width b), A.size ≤ budget c N p b ∧
      ∀ x y, A.program.answer A.output (Fin.append x y) = Stream.select a b sw z.val x y := by
  let a := allocation N p t b
  have big : 3*b < 2^a.d := DiagramWindow.grid_range (p := p) (r := t) small
  have length : a.K-1 ≤ 2^a.d := by
    change Nat.sqrt (2*b)+1-1 ≤ _
    have := Nat.sqrt_le_self (2*b)
    omega
  have le : sizeBits b ≤ width a := by
    have h : sizeBits b ≤ a.d := (Factor.bits small).trans_eq (Nat.add_comm _ _)
    rw [width]
    omega
  have cap : z.val < 2^a.d + 2^a.d := by omega
  have lim : b < 2^a.d := by omega
  have nz : 0 < one a + one a := by
    have h : 0 < a.d := Nat.add_pos_left (by decide : 0 < 2) _
    rw [one]
    omega
  obtain ⟨A,cost,act⟩ := law nz (by unfold width;omega) le
    (horizontal (lane a sw) (lane a (!sw)) length lim cap)
    (vertical (lane a sw) (lane a (!sw)) length lim cap)
  refine ⟨A,cost.trans (spent _ _ _ _ _),fun x y => ?_⟩
  rw [act]
  exact selected _ _ _ _

def query (law : Compiler c) (small : b ≤ 2*N) (p t : ℕ) :
    Stream.Query (allocation N p t b) b (budget c N p b) where
  ask sw z := (available law small p t sw z).choose
  price sw z := (available law small p t sw z).choose_spec.1
  answer sw z := (available law small p t sw z).choose_spec.2

end Fourier.Staircase.Profile.EdgeScan.Unsigned
