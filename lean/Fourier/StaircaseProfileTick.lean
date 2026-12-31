import Fourier.StaircaseProfileToggle

/-!
# Updating one length register on one public slot

A slot addressed in the frozen marker register controls a telescoping
difference of successive binary lengths. The digit array is still blank
at this point, so a permanent zero control is always available.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.Factor.Tick
open CliffordT CliffordT.Boolean CliffordT.Boolean.Compare RectangleSchedule.UnitGrid.Chunks.Binary

variable {m h q w p : ℕ} (i : Fin h) (a : Fin w → Fin q) (j : ℕ)

def slot (m q : ℕ) : Fin (m+2) ↪ Fin (size m h q) where
  toFun k := Fin.natAdd _ ((finProdFinEquiv (i,k)).castAdd q)
  inj' _ _ e := (Prod.mk.inj (finProdFinEquiv.injective
    (Fin.castAdd_injective _ _ (Fin.natAdd_injective _ _ e)))).2

def low (m q : ℕ) : Fin (size m h q) :=
  (finProdFinEquiv (i,(0 : Fin (m+2)))).castAdd _

def src (m h : ℕ) (a : Fin w → Fin q) : Fin w → Fin (size m h q) :=
  fun k => Fin.natAdd (front m h) (Fin.natAdd (front m h) (a k))

def diff (m j : ℕ) : Bits (m+2) := fun k => Digit.binary _ j k ^^ Digit.binary _ (j+1) k

theorem room (p : ℕ) (le : w ≤ m+2) :
    size m h q + (0+5*w) + (m+2) ≤ size m h q + Digit.scratch (m+2) p + 1 := by
  rw [Digit.scratch,Arithmetic.Cordic.tape_size,Digit.count_size]
  omega

def pulse (p : ℕ) (le : w ≤ m+2) :=
  Toggle.circuit (low i m q) (src m h a) (diff m j) (slot i m q) (room p le)

theorem price (p : ℕ) (le : w ≤ m+2) :
    (pulse i a j p le).length ≤ 303*(m+2) :=
  (Toggle.price _ _ _ _ _).trans (by omega)

variable (z : Fields m h) (tag : Bits q)

def base := data (fun _ => blank _) z tag

theorem at_slot (k : _) : base z tag (slot i m q k) = z i k := by
  simp only [base,data,slot,Function.Embedding.coeFn_mk,Fin.append_right,Fin.append_left,field_at]

theorem at_low : base z tag (low i m q) = false := by
  rw [base,data,low,Fin.append_left];rfl

theorem at_src : base z tag ∘ src m h a = tag ∘ a := by
  funext k
  simp only [base,data,src,Function.comp_apply,Fin.append_right]

theorem beyond (y : Fields m h) (eq : ∀ l, l ≠ i → z l = y l) :
    SameOutside (slot i m q) (base z tag) (base y tag) := by
  intro k off
  cases k using Fin.addCases with
  | left k => simp only [base,data,Fin.append_left]
  | right k =>
    cases k using Fin.addCases with
    | right k => simp only [base,data,Fin.append_right]
    | left k =>
      obtain ⟨⟨l,t⟩,rfl⟩ := finProdFinEquiv.surjective k
      have ne : l ≠ i := by rintro rfl; exact off ⟨t,rfl⟩
      simp only [base,data,Fin.append_right,Fin.append_left,field_at,eq _ ne]

theorem next (p : ℕ) (le : w ≤ m+2) (y : Fields m h)
    (eq : ∀ l, l ≠ i → z l = y l)
    (on : 0 < value (tag ∘ a) → z i = Digit.binary _ j ∧ y i = Digit.binary _ (j+1))
    (off : ¬0 < value (tag ∘ a) → z i = y i) :
    eval (pulse i a j p le) (state p (fun _ => blank _) z tag) =
      state p (fun _ => blank _) y tag := by
  refine Toggle.update _ _ _ _ _ (base z tag) (base y tag) (at_low _ _ _) (at_low _ _ _)
    ((at_src _ _ _).trans (at_src _ _ _).symm) (beyond i z tag y eq) ?_
  intro k
  rw [at_slot,at_slot,Toggle.val,at_src]
  split
  · next yes =>
    rw [(on yes).1,(on yes).2,diff]
    simp
  · next no => simp [off no,blank]

end Fourier.Staircase.Profile.Factor.Tick
