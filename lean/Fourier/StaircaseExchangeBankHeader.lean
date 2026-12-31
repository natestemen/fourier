import Fourier.StaircaseExchangeBankMux

/-!
# Static controls for the two row banks

A row-enable bit is shared by all the columns of that row. A
single retained end diagram supplies the missing right neighbor
in the last column. The two constants and a zero scratch bank
allow direct wiring of the standby answers.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks CliffordT

def size (m c d w : ℕ) := 2*c+(vertexSize m+(2+(d+w)))

variable {m n c q d w : ℕ} {s : Array.Slot}

def controls (B : Banks c) : Bits (2*c) := fun i => (rank B i.val).isSome

def pack (B : Banks c) (e : Bits (vertexSize m)) (x : Bits d) (w : ℕ) : Bits (size m c d w) :=
  Fin.append (controls B) (Fin.append e
    (Fin.append (fun j : Fin 2 => decide (j.val = 1)) (Fin.append x (fun _ : Fin w => false))))

def inject {ι : Type} (h : ι ↪ Bits d) (P : ι → Panel m c q) (w : ℕ) :
    ι ↪ Bits (size m c d w) where
  toFun i := pack (banks (P i)) (shape m (P i).geom.right) (h i) w
  inj' := by
    intro i j eq
    exact h.injective (Binary.pieces (Binary.pieces (Binary.pieces (Binary.pieces eq).2).2).2).1

abbrev full (m n c q d w : ℕ) := n+(size m c d w+file m c q)

variable (m n c q d w) (s : Array.Slot) (small : s ∈ Array.order c q)

def toHeader (i : Fin (size m c d w)) : Fin (full m n c q d w) :=
  Fin.natAdd n (i.castAdd _)

def enable (small : s ∈ Array.order c q) : Fin (full m n c q d w) :=
  let i : Fin (2*c) := ⟨(unmasked c s).1, by
    have h := slots small;unfold unmasked;split <;> simp <;> omega⟩
  toHeader m n c q d w (i.castAdd _)

def constant (x : Bool) : Fin (full m n c q d w) :=
  let i : Fin 2 := ⟨x.toNat,by cases x <;> decide⟩
  toHeader m n c q d w (Fin.natAdd (2*c) (Fin.natAdd (vertexSize m) (i.castAdd _)))

def aux (j : Fin w) : Fin (full m n c q d w) :=
  toHeader m n c q d w (Fin.natAdd (2*c) (Fin.natAdd (vertexSize m)
    (Fin.natAdd 2 (Fin.natAdd d j))))

def neighbor (j : ℕ) (i : Fin (vertexSize m)) : Fin (full m n c q d w) :=
  if lt : j < 2*c+q then
    Fin.natAdd n (Fin.natAdd (size m c d w)
      (Fin.natAdd (2*c*q) (finProdFinEquiv (⟨j,lt⟩,i))))
  else toHeader m n c q d w (Fin.natAdd (2*c) (i.castAdd _))

def restore (j : ℕ) : Fin (vertexSize m+1) → Fin (full m n c q d w) :=
  Fin.cons (α := fun _ => Fin (full m n c q d w)) (constant m n c q d w false)
    (neighbor m n c q d w j)

variable {m n c q d w s} (B : Banks c) (e : Bits (vertexSize m)) (x : Bits d)
    (y : Bits n) (v : Bits (file m c q))

abbrev raw (w : ℕ) := string (pack B e x w) y v

theorem selected (hs : s ∈ Array.order c q) :
    raw B e x y v w (enable m n c q d w s hs) = (actual B s).isSome := by
  rw [live B s (slots hs)]
  simp only [raw,string,pack,enable,toHeader,Fin.append_right,Fin.append_left,controls,
    Option.isSome_map]

theorem literal (b : Bool) :
    raw B e x y v w (constant m n c q d w b) = b := by
  cases b <;> simp [raw,string,pack,constant,toHeader]

theorem scratch (j : Fin w) :
    raw B e x y v w (aux m n c q d w j) = false := by
  simp only [raw,string,pack,aux,toHeader,Fin.append_right,Fin.append_left]

theorem previous (j : ℕ) :
    raw B e x y v w ∘ restore m n c q d w j = fallback j e v := by
  funext i
  cases i using Fin.cases with
  | zero => rw [Function.comp_apply,restore,Fin.cons_zero,literal,fallback,Fin.cons_zero]
  | succ i =>
    rw [Function.comp_apply,restore,Fin.cons_succ,fallback,Fin.cons_succ,neighbor,vertexAt]
    split <;> simp only [raw,string,pack,toHeader,Fin.append_left,Fin.append_right]

end Fourier.Staircase.Exchange.OpenRun.Padding.Prefix
