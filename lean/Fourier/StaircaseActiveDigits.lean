import Fourier.StaircaseActiveTape

/-!
# Reading signed short axes by fixed references

A tall shape is transposed simply by swapping the two shortened axes,
controlled by the recorded orientation. All larger words are zero
extensions of the physical fields.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active
open CliffordT DiagramWindow Budget RectangleSchedule.UnitGrid.Chunks

variable {α : Type} {n k w m l : ℕ} {X : Input α}

theorem same_bit {i : Fin w} {j : Fin l} (e : i.val = j.val) (a : ℕ) :
    Digit.binary w a i = Digit.binary l a j := by
  induction w generalizing l a with
  | zero => exact Fin.elim0 i
  | succ w ih =>
    cases l with
    | zero => exact Fin.elim0 j
    | succ l =>
      cases i using Fin.cases <;> cases j using Fin.cases <;>
        simp only [Fin.val_succ,Fin.val_zero] at e <;>
        first | omega | simp only [Digit.binary,Fin.cons_zero,Fin.cons_succ] <;> exact ih (by omega) _

theorem high_zero (a : ℕ) (i : Fin w) (lt : a < 2^i.val) : Digit.binary w a i = false := by
  induction w generalizing a with
  | zero => exact Fin.elim0 i
  | succ w ih =>
    cases i using Fin.cases with
    | zero =>
      simp only [Fin.val_zero,pow_zero] at lt
      simp [Digit.binary,show a = 0 by omega]
    | succ i =>
      rw [Digit.binary,Fin.cons_succ]
      rw [Fin.val_succ,pow_succ] at lt
      exact ih _ _ (by omega)

theorem first_bit (i : Fin w) (e : i.val = 0) (a : Bool) :
    Digit.binary w a.toNat i = a := by
  rw [same_bit (j := (0 : Fin 1)) e]
  cases a <;> rfl

theorem bool_lt (h : 0 < w) (x : Bool) : x.toNat < 2^w := by
  have b : 2 ≤ 2^w := Nat.le_self_pow h.ne' _
  cases x <;> simp
  omega

theorem dim_lt (m : ℕ) : m < 2^sizeBits m := by
  unfold sizeBits
  rw [pow_add]
  have := Layout.ceilLog_cover (m+1)
  omega

def Reads (x : α → Bits n) (y : α → Bits k) :=
  ∀ i, ∃ j, ∀ a, x a j = y a i

theorem Reads.left {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}
    (h : Reads x (fun a => Fin.append (y a) (z a))) : Reads x y := by
  intro i
  obtain ⟨j,f⟩ := h (i.castAdd _)
  exact ⟨j,fun a => (f a).trans (Fin.append_left _ _ _)⟩

theorem Reads.right {x : α → Bits n} {y : α → Bits k} {z : α → Bits l}
    (h : Reads x (fun a => Fin.append (y a) (z a))) : Reads x z := by
  intro i
  obtain ⟨j,f⟩ := h (Fin.natAdd _ i)
  exact ⟨j,fun a => (f a).trans (Fin.append_right _ _ _)⟩

theorem Reads.head {x : α → Bits n} {y : α → Bool} {z : α → Bits k}
    (h : Reads x (fun a => Fin.cons (α := fun _ => Bool) (y a) (z a))) :
    ∃ j, ∀ a, x a j = y a := by
  obtain ⟨j,f⟩ := h 0
  exact ⟨j,fun a => (f a).trans (Fin.cons_zero _ _)⟩

theorem Reads.tail {x : α → Bits n} {y : α → Bool} {z : α → Bits k}
    (h : Reads x (fun a => Fin.cons (α := fun _ => Bool) (y a) (z a))) : Reads x z := by
  intro i
  obtain ⟨j,f⟩ := h i.succ
  exact ⟨j,fun a => (f a).trans (Fin.cons_succ _ _ _)⟩

def Input.flags (X : Input α) (f : α → Bits k) (short : k ≤ X.cap) (get : Reads X.data f) :
    X.Has (fun a i => (f a i).toNat) :=
  ⟨X.wire _ (by
    intro i
    obtain ⟨⟨j,b⟩,rfl⟩ := finProdFinEquiv.surjective i
    by_cases e : b.val = 0
    · obtain ⟨z,h⟩ := get j
      exact .inl ⟨z,fun a => (Binary.field_at _ j b).trans ((first_bit b e _).trans (h a).symm)⟩
    · refine .inr ⟨false,fun a => (Binary.field_at _ j b).trans (high_zero _ b ?_)⟩
      exact bool_lt (by omega) _),fun _ _ => bool_lt X.big _,short⟩

def Input.Has.flags {f : α → Bits k} (A : X.Has (fun a i => (f a i).toNat)) :
    X.Emits f :=
  (A.work.select (fun i => finProdFinEquiv (i,⟨0,X.big⟩))).map f
    (fun a => funext fun i => by
      rw [Function.comp_apply,pack,Binary.field_at];exact first_bit _ rfl _)

structure Room (X : Input α) (m : ℕ) : Prop where
  digits : sizeBits m ≤ X.width
  space : m+2 < 2^X.width
  room : ambient m + ambient m ≤ X.cap
  upper : ambient m ≤ m
  pos : 0 < ambient m

def leg (b : Bool) (D : YoungDiagram) (i : ℕ) :=
  if b then D.colLen i else D.rowLen i

theorem leg_bound (b : Bool) (D : YoungDiagram) (i : ℕ) : leg b D i ≤ D.card := by
  cases b
  · exact row_bound _ _
  · exact col_bound _ _

theorem shape_at (b : Bool) (D : YoungDiagram) (i : Fin (ambient m)) (j : Fin (sizeBits m)) :
    shape m D (finProdFinEquiv (i,if b then Fin.natAdd (sizeBits m) j else j.castAdd (sizeBits m))) =
    Digit.binary (sizeBits m) (leg b D i.val) j := by
  cases b <;> simp only [shape,Binary.array,Binary.field_at,dif_pos i.isLt,axes,
    leg,Binary.pair,Binary.number,Fin.append_left,Fin.append_right,Bool.false_eq_true,↓reduceIte]

def Room.axes (H : Room X m) (D : α → YoungDiagram) (fit : ∀ a, (D a).card ≤ m)
    (data : Reads X.data (fun a => shape m (D a))) (b : Bool) :
    X.Has (fun a (i : Fin (ambient m)) => leg b (D a) i.val) :=
  ⟨X.wire (fun a => pack X.width (fun i : Fin (ambient m) => leg b (D a) i.val)) (by
    intro j
    obtain ⟨⟨i,t⟩,rfl⟩ := finProdFinEquiv.surjective j
    by_cases low : t.val < sizeBits m
    · let r := t.castLT low
      obtain ⟨z,g⟩ := data (finProdFinEquiv (i,if b then Fin.natAdd (sizeBits m) r
        else r.castAdd (sizeBits m)))
      refine .inl ⟨z,fun a => ?_⟩
      simp only [pack,Binary.field_at,g,shape_at]
      exact same_bit (i := t) (j := r) rfl _
    · refine .inr ⟨false,fun a => (Binary.field_at _ i t).trans (high_zero _ t ?_)⟩
      exact ((leg_bound _ _ _).trans (fit a)).trans_lt ((dim_lt _).trans_le
        (Nat.pow_le_pow_right (by decide) (by omega)))),
    fun a _ => ((leg_bound _ _ _).trans (fit a)).trans_lt (by have := H.space;omega),
    (Nat.le_add_right _ _).trans H.room⟩

end Fourier.Staircase.Exchange.OpenRun.Padding.Active
