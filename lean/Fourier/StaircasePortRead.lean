import Fourier.StaircasePortWord
import Fourier.BooleanGather

/-!
# Uncomputing occupations by one public batch lookup

Keys are the complete binary seed words in the second bank. The
payload is a single constant bit. Every real key occurs exactly once
and the dummy prefix is disjoint from the requests.
-/

noncomputable section
namespace Fourier.Staircase.Port.Reader
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
open CliffordT.Boolean.Arithmetic.Cordic

variable (a : FiniteExterior.Plan)

def pin : Fin (span a) := Fin.last _

def slot (i : Fin (2^a.height)) (j : Fin (Antisym.bits a)) : Fin (span a) :=
  (Fin.natAdd (Transfer.bank a.height (Antisym.bits a))
    (finProdFinEquiv (i.castSucc,j))).castSucc

def table : Gather.Bank (span a) 2 a.height (Antisym.bits a) 1 where
  tape := seed .nil (pin a)
  z := zeroRef (span a)
  one := oneRef (span a)
  source i j := (slot a i j).castAdd 2
  val _ _ := oneRef (span a)
  request i := literal (zeroRef (span a)) (oneRef (span a)) (Antisym.bits a) (2^a.height+i.val)

theorem o (x : Bits (span a)) : (table a).tape.values x (table a).one = true :=
  seed_one _ _ _

theorem z (x : Bits (span a)) : (table a).tape.values x (table a).z = false :=
  seed_zero _ _ _

theorem request (x : Bits (span a)) (i : Fin (2^a.height)) :
    read (table a).tape ((table a).request i) x = 2^a.height+i.val := by
  have head := Nat.pow_le_pow_right (show 0 < 2 by decide) (width a)
  rw [pow_succ] at head
  exact read_literal _ _ _ _ (z a x) (o a x) _ _ (by omega)

theorem unit_read (b : Bits 1) : Compare.value b = (b 0).toNat := by
  rw [value_last]
  change 0 + 2^0*(b 0).toNat = _
  simp

theorem payload (x : Bits (span a)) (i : Fin (2^a.height)) :
    read (table a).tape ((table a).val i) x = 1 := by
  rw [Arithmetic.read,unit_read]
  exact congrArg Bool.toNat (o a x)

variable {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Exterior.Basis α k)

theorem source (i : Fin (2^a.height)) :
    read (table a).tape ((table a).source i) (pair a ca hk P) = (bank a ca hk P i).val := by
  have eq : (table a).tape.values (pair a ca hk P) ∘ (table a).source i =
      Digit.binary (Antisym.bits a) (bank a ca hk P i).val := by
    funext j
    refine (seed_keeps .nil (pin a) (pair a ca hk P) (slot a i j) ((slot a i j).castAdd 2) rfl).trans ?_
    simp only [Program.values,pair,slot,Antisym.packed,Transfer.pack,Fin.snoc_castSucc,Transfer.bank,
      Fin.append_right,Transfer.bits,Equiv.symm_apply_apply,Antisym.padded,Fin.val_castSucc,dif_pos i.isLt]
  rw [Arithmetic.read,eq,Digit.binary_value _ _ (bank a ca hk P i).isLt]

theorem number (j : Fin (2^a.height)) :
    (table a).result.number (pair a ca hk P) (Gather.ask j) = (occupied a ca P j).toNat := by
  rw [Gather.Bank.query _ _ (z a _) (o a _)]
  have eq (i : Fin (2^a.height)) :
      ((table a).tape.values (pair a ca hk P) ∘ (table a).source i =
        (table a).tape.values (pair a ca hk P) ∘ (table a).request j) ↔
      (bank a ca hk P i).val = 2^a.height+j.val := by
    rw [← Digit.value_injective.eq_iff,← source a ca hk P i,← request a (pair a ca hk P) j]
    rfl
  simp only [eq,payload,query]
  cases occupied a ca P j <;> rfl

def erase : Job (span a) (2^a.height) where
  size := Gather.Bank.last a.height (Antisym.bits a) 1 2
  program := (table a).result.tape
  output j := (table a).result.reg (Gather.ask j) 0

theorem erased : (erase a).program.answer (erase a).output (pair a ca hk P) = occupied a ca P := by
  funext j
  have t := number a ca hk P j
  rw [Arithmetic.Frame.number,unit_read] at t
  have inj : Function.Injective Bool.toNat := by decide
  exact inj t

theorem price : (erase a).size ≤ 2 + 50*2^a.height*(a.height+1)^2*(Antisym.bits a+2) :=
  Gather.Bank.price _ _ _ _

end Fourier.Staircase.Port.Reader
