import Fourier.StaircasePortSelect

/-!
# Compiling the two seed banks, including their sentinels

The active data span only the first bank pair. The permutation,
comparison history and answer registers of the antisymmetrizer
are initially zero, so none is touched by the port encoder.
-/

noncomputable section
namespace Fourier.Staircase.Port
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic

variable (a : FiniteExterior.Plan) {α : Type} [LinearOrder α] [Fintype α] {k : ℕ}
    (ca : Fintype.card α ≤ a.K) (hk : k ≤ a.K) (P : Exterior.Basis α k)

def span := Transfer.width a.height (Antisym.bits a)
def pair : Bits (span a) := Antisym.packed (fun _ => 0) (bank a ca hk P)

namespace Sorter

def constant (h : ℕ) (b : Bool) : Fin (2^h+cost h) := if b then u h else z h

theorem const_at (h : ℕ) (x : Bits (2^h)) (b : Bool) :
    (tape h).tape.values x (constant h b) = b := by
  cases b <;> simp [constant,one_bit,zero_bit]

def data (i : ℕ) : Word (Antisym.bits a) (2^a.height+cost a.height) :=
  if hi : i < 2^a.height then refs a.height (width a) ⟨i,hi⟩
  else constant a.height ∘ Digit.binary (Antisym.bits a) (2^Antisym.bits a - 1)

theorem data_at (i : ℕ) :
    (tape a.height).tape.values (occupied a ca P) ∘ data a i = Antisym.padded (bank a ca hk P) i := by
  by_cases hi : i < 2^a.height
  · rw [data,dif_pos hi,Antisym.padded,dif_pos hi]
    exact answer a ca hk P _
  · funext j
    simp only [Function.comp_apply,data,dif_neg hi,Antisym.padded,const_at]

def firstBank := Transfer.bits a.height (Antisym.bits a)
  (Antisym.padded (fun _ : Fin (2^a.height) => (0 : Antisym.Codeword (Antisym.bits a))))

def secondBank (i : Fin (Transfer.bank a.height (Antisym.bits a))) :=
  let j : Fin (2^a.height+1) × Fin (Antisym.bits a) := finProdFinEquiv.symm i
  data a j.1.val j.2

def write : Job (2^a.height) (span a) where
  size := cost a.height
  program := (tape a.height).tape
  output := Fin.snoc (α := fun _ => Fin (2^a.height+cost a.height))
    (Fin.append (constant a.height ∘ firstBank a) (secondBank a)) (z a.height)

theorem written : (write a).program.answer (write a).output (occupied a ca P) = pair a ca hk P := by
  funext j
  unfold span Transfer.width at j
  cases j using Fin.lastCases with
  | last => simp only [write,Program.answer,Fin.snoc_last,zero_bit,pair,Antisym.packed,Transfer.pack]
  | cast j =>
    cases j using Fin.addCases with
    | left j =>
      simp only [write,Program.answer,Fin.snoc_castSucc,pair,Antisym.packed,Transfer.pack,Fin.append_left,
        Function.comp_apply,const_at,firstBank]
    | right j =>
      simp only [write,Program.answer,Fin.snoc_castSucc,pair,Antisym.packed,Transfer.pack,Fin.append_right]
      let t : Fin (2^a.height+1) × Fin (Antisym.bits a) := finProdFinEquiv.symm j
      exact congrFun (data_at a ca hk P t.1.val) t.2

end Sorter
end Fourier.Staircase.Port
