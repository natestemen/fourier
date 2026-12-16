import Fourier.BankEncoding
import Fourier.GridTape

/-!
# A common tape for every public round

The physical prefix consists of size, reference, saved tableaux,
pending matches and path increments. The trailing work bits are
always zero on encoded labels. The endpoint codes occupy the clean
memory sectors of the initial and terminal grids.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
open Layout CliffordT Young Strip BandKernel.Transport Contents.Reading.Bank

variable {n b r : ℕ} {R : Type} (ref : R ↪ Bits r) (a : ℕ) (s : Orientation)

def wires (n b r a : ℕ) :=
  sizeBits n + (r + (bankBits n b + (Position.cutBits n + a)))

theorem wire_bound (sch : Schedule b) (small : n ≤ b) :
    wires n b r a ≤ (18*b+1)*sizeBits n + r + a := by
  have t := bank_bound n sch
  have u : Position.cutBits n = 6*n*sizeBits n := by unfold Position.cutBits width; ring
  have v := Nat.mul_le_mul_right (sizeBits n) (Nat.mul_le_mul_left 6 small)
  unfold wires
  rw [u, Nat.add_mul,one_mul]
  nlinarith

def raw (C : Cuts n b) (i : Register C s R) : Bits (wires n b r a) :=
  Fin.append (number n i.1.val) (Fin.append (ref i.2.1)
    (Fin.append (bank n i.2.2.1) (Fin.append
      ((C i.1 i.2.2.1).encode i.2.2.2 n) (fun _ : Fin a => false))))

def internal (C : Cuts n b) : Register C s R ↪ Bits (wires n b r a) where
  toFun := raw ref a s C
  inj' := by
    rintro ⟨d,v,m,x⟩ ⟨e,u,k,y⟩ h
    obtain ⟨he,t⟩ := pieces h
    have hde := Fin.ext (number_inj (Nat.le_of_lt_succ d.isLt) (Nat.le_of_lt_succ e.isLt) he)
    subst e
    obtain ⟨hr,t⟩ := pieces t
    have eq : v = u := ref.injective hr
    subst u
    obtain ⟨hm,t⟩ := pieces t
    have mEq : m = k := bank_inj (Nat.le_of_lt_succ d.isLt) hm
    subst k
    have xEq : x = y := (C d m).encode_inj (Nat.le_of_lt_succ d.isLt) (pieces t).1
    subst y
    rfl

def lift {F : Fin (n+1) → Type} {C : Cuts n b}
    (e : ∀ d, F d ≃ LabelsAt s (C d (blank _))) :
    ((Σ d, F d) × R) ↪ Register C s R where
  toFun i := ⟨i.1.1,i.2,blank _,e i.1.1 i.1.2⟩
  inj' := by
    rintro ⟨⟨d,x⟩,v⟩ ⟨⟨t,y⟩,u⟩ h
    have dt : d = t := congrArg Sigma.fst h
    subst t
    have eq := eq_of_heq (Sigma.mk.inj h).2
    have vu : v = u := (Prod.mk.inj eq).1
    have xy : x = y := (e d).injective (eq_of_heq (Sigma.mk.inj (Prod.mk.inj eq).2).2)
    subst u
    subst y
    rfl

variable (sch : Schedule b) (small : n ≤ b)

def initialCode : Input n R ↪ Register (startCuts sch small) s R :=
  lift s (fun d => (native s d.val).symm.trans
    (orderEquiv _ _ (rearranged sch (atSize small d) (blank _))))

def outputCode (n b : ℕ) : Output n R ↪ Register (endCuts n b) s R :=
  lift s (fun d => terminalEquiv s d.val)

def tape : Tape n b (wires n b r a) s R where
  input := (initialCode s sch small).trans (internal ref a s _)
  output := (outputCode s n b).trans (internal ref a s _)
  internal := internal ref a s

end Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
