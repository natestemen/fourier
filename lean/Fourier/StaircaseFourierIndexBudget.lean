import Fourier.StaircaseFourierIndexSequence

/-!
# The ranked extraction bill

Use the actual capacity of every rank in both axes. Replacing every
rank by the largest still costs at most the local Fourier scale, since
there are at most sqrt(b) ranks. The preparation count is separate.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index
open CliffordT Young Contents Carrier.Circuit RectangleSchedule.UnitGrid

variable {ι : Type} [Fintype ι] {m p q u N : ℕ}

theorem repeat_totals (k : ℕ) (xs : List ℕ) :
    (List.replicate k xs).flatten.length = k*xs.length ∧
    (List.replicate k xs).flatten.sum = k*xs.sum := by
  induction k with
  | zero => simp
  | succ k ih =>
    rw [List.replicate_succ,List.flatten_cons,List.length_append,List.sum_append,
      ih.1,ih.2,Nat.succ_mul,Nat.succ_mul]
    omega

theorem per_rank (w : ℕ) (turn : Bool) :
    let xs := if turn then (List.range (ranks w)).map (fun j => w/(j+1)) else [w]
    xs.length ≤ ranks w ∧ xs.sum ≤ w*ranks w := by
  have h : 1 ≤ ranks w := Nat.succ_pos _
  cases turn with
  | false => exact ⟨h,Nat.le_mul_of_pos_right _ h⟩
  | true =>
    simp only [if_true,List.length_map,List.length_range,le_refl,true_and]
    generalize ranks w = k
    induction k with
    | zero => simp
    | succ k ih =>
      rw [List.range_succ,List.map_append,List.sum_append,Nat.mul_succ]
      exact Nat.add_le_add ih (show w/(k+1)+0 ≤ w by simpa using Nat.div_le_self w (k+1))

theorem totals (b : ℕ) (turn : Bool) :
    (widths b turn).length ≤ 2*Bands.slots b*ranks (b/M) ∧
    (widths b turn).sum ≤ 4*b*ranks (b/M) := by
  have h := per_rank (b/M) turn
  unfold widths
  dsimp only
  rw [(repeat_totals _ _).1,(repeat_totals _ _).2]
  refine ⟨Nat.mul_le_mul_left _ h.1,(Nat.mul_le_mul_left _ h.2).trans ?_⟩
  rw [show 2*Bands.slots b*(b/M*ranks (b/M)) =
    2*(Bands.slots b*(b/M))*ranks (b/M) by ring]
  exact (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left 2 (Bands.slots_width b))).trans_eq (by ring)

variable {b G : ℕ} {x y : Image m q}

theorem charged (big : M ≤ b) (turn : Bool) (m p G : ℕ) :
    fee m p G (widths b turn).sum ≤ 4*G*volume m p b ∧
      2*(widths b turn).length ≤ quota b := by
  have h := totals b turn
  have r : ranks (b/M) ≤ radius b := (Sweep.width_sqrt big).trans
    ((Nat.sqrt_le_sqrt (by omega : b ≤ 2*b)).trans (Nat.le_succ _))
  have count := h.1.trans (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ (Bands.slots_le big)))
  have hb : 1 ≤ b := (by decide : 1 ≤ M).trans big
  constructor
  · unfold fee
    apply (Nat.mul_le_mul_right _ (Nat.mul_le_mul_left G
      (h.2.trans (Nat.mul_le_mul_left _ r)))).trans_eq
    unfold volume Sweep.Mobile.step radius
    ring
  · apply (Nat.mul_le_mul_left _ count).trans
    unfold quota
    have e : 4*(2*M+1) ≤ 16*(2*M+1)*b :=
      (Nat.mul_le_mul_right _ (by decide : 4 ≤ 16)).trans (Nat.le_mul_of_pos_right _ hb)
    exact (show 2*(2*(2*M+1)*ranks (b/M)) = 4*(2*M+1)*ranks (b/M) by ring).le.trans
      (Nat.mul_le_mul_right _ e)

def Chain.fourier {turn : Bool} {H : ℕ} (C : Chain p (2*b) G x y (widths b turn))
    (big : M ≤ b) (le : 4*G ≤ H) :
    Block p x y (if turn then turns b else ends b) (H*volume m p b) (quota b) :=
  C.block.limit (by rw [width_calls])
    ((charged big turn m p G).1.trans (Nat.mul_le_mul_right _ le)) (charged big turn m p G).2

end Fourier.Staircase.Transform.Index
