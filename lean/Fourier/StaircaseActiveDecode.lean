import Fourier.StaircaseActiveModes

/-!
# Decoding both axes from the free-mode dictionary

Lookup returns at most one bit at every positive key, even though
zero can occur many times in the sorted padding. To recover a column
height we query just one row at the adjacent horizontal endpoint.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget

variable {α : Type} {m n k : ℕ} {X : Input α} {R S M : α → YoungDiagram}
    {v : α → Fin k → ℕ} {bits : α → Bits k}

structure Dictionary (X : Input α) (v : α → Fin k → ℕ) (bits : α → Bits k) where
  keys : X.Has v
  once : ∀ a i j, 0 < v a i → v a i = v a j → i = j
  mask : X.Has (fun a i => (bits a i).toNat)

namespace Dictionary

variable (T : Dictionary X v bits) {q : α → Fin n → ℕ}

include T in
theorem bit (a : α) (t : ℕ) (gt : 0 < t) : amount (v a) (bits a) t ≤ 1 := by
  rw [amount]
  by_cases e : ∃ i, v a i = t
  · obtain ⟨j,rfl⟩ := e
    rw [Finset.sum_eq_single j]
    · simp
      exact Bool.toNat_le _
    · intro i _ ne
      exact if_neg (fun eq => ne (T.once a j i gt eq.symm).symm)
    · simp
  · rw [Finset.sum_eq_zero (fun i _ => if_neg (fun h => e ⟨i,h⟩))]
    exact Nat.zero_le _

def read (Q : X.Has q) (positive : ∀ a i, 0 < q a i) :
    X.Has (fun a i => amount (v a) (bits a) (q a i)) :=
  T.keys.scan T.mask Q false _ (by
    intro a i
    unfold aggregate amount
    simp only [Bool.false_eq_true,↓reduceIte]
    exact Finset.sum_congr rfl fun j _ => by simp only [eq_comm]) (by
      intro a i
      have := T.bit a _ (positive a i)
      exact lt_of_le_of_lt this (by have b : 2 ≤ 2^X.width := Nat.le_self_pow X.big.ne' _;omega))

def star (H : Room X m) (hit : α → Bool)
    (e : ∀ a, amount (v a) (bits a) 1 = (hit a).toNat) : X.Emits (fun a (_ : Fin 1) => hit a) :=
  let Q := X.fixed (fun _ : Fin 1 => 1) (H.pos.trans_le H.short) (fun _ =>
    show 1 < 2^X.width by have := H.space;omega)
  let entry := T.read Q (fun _ _ => Nat.zero_lt_one)
  Input.Has.flags (f := fun a _ => hit a) (entry.change _ (fun a _ => e a))

variable (H : Room X m) (U : Axes X m R) (V : Axes X m S) (fit : ∀ a, (M a).card ≤ m)
    (valley : ∀ a i, (M a).rowLen i = (R a).rowLen i -
      (if (S a).rowLen i < (R a).rowLen i then 1 else amount (v a) (bits a) (i+2)))
    (peak : ∀ a i, (M a).rowLen i = (S a).rowLen i +
      (if (S a).rowLen i < (R a).rowLen i then 1 else amount (v a) (bits a) (i+1)))
    (Q : X.Has q) (small : ∀ a i, q a i ≤ m)

def before : X.Has (fun a i => (M a).rowLen (q a i)) :=
  let z := X.zeros Q.short
  let offset := Q.scalar z z z z (.plus .left (.plus .one .one)) (by decide)
    (fun a i => q a i + 2) (fun _ _ => rfl) (fun a i =>
      (Nat.add_le_add_right (small a i) 2).trans_lt H.space)
  let readout := T.read offset (fun _ _ => by omega)
  (U.query H Q).scalar (V.query H Q) readout z z
    (.minus .left (.choose .right .left .one .third)) (by decide) _
    (fun a i => (valley a (q a i)).symm)
    (fun a i => H.below ((row_bound _ _).trans (fit a)))

def after : X.Has (fun a i => (M a).rowLen (q a i)) :=
  let z := X.zeros Q.short
  let offset := Q.scalar z z z z (.plus .left .one) (by decide)
    (fun a i => q a i + 1) (fun _ _ => rfl) (fun a i =>
      (Nat.add_le_add (small a i) (by decide : 1 ≤ 2)).trans_lt H.space)
  let readout := T.read offset (fun _ _ => Nat.succ_pos _)
  (U.query H Q).scalar (V.query H Q) readout z z
    (.plus .right (.choose .right .left .one .third)) (by decide) _
    (fun a i => (peak a (q a i)).symm)
    (fun a i => H.below ((row_bound _ _).trans (fit a)))

def valleyAxes (horizontal : ∀ a, Horizontal (M a) (S a)) : Axes X m M :=
  let z := X.zeros H.short
  let cols := V.cols
  let corner := T.before H U V fit valley cols.pred (fun a i =>
    (Nat.sub_le _ _).trans ((col_bound _ _).trans (V.fit a)))
  ⟨fit,T.before H U V fit valley H.indices (fun _ i => i.isLt.le.trans H.upper),
    cols.scalar corner H.indices z z (.minus .left (.choose .third .right .zero .one))
      (by decide) _ (by
        intro a i
        rw [valley_cols (horizontal a) i.val,test_bit]
        simp only [Formula.value]
        split_ifs <;> omega)
      (fun a i => H.below ((col_bound _ _).trans (fit a)))⟩

def peakAxes (horizontal : ∀ a, Horizontal (R a) (M a)) : Axes X m M :=
  let z := X.zeros H.short
  let cols := U.cols
  let corner := T.after H U V fit peak cols (fun a i =>
    (col_bound _ _).trans (U.fit a))
  ⟨fit,T.after H U V fit peak H.indices (fun _ i => i.isLt.le.trans H.upper),
    cols.scalar corner H.indices z z (.plus .left (.choose .third .right .one .zero))
      (by decide) _ (by
        intro a i
        rw [peak_cols (horizontal a) i.val,test_bit]
        simp only [Formula.value])
      (fun a i => H.below ((col_bound _ _).trans (fit a)))⟩

end Dictionary
end Fourier.Staircase.Exchange.OpenRun.Padding.Active
