import Fourier.StaircaseExchangeBankDecode

/-!
# A field of fixed wires for the inverse Boolean computation

The payload to erase has only one hit bit and one vertex. The
untouched register can therefore be much wider than the output of
the inverse computation.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule.UnitGrid.Chunks CliffordT

structure Touch (c q : ℕ) where
  hit : Fin (2*c*q)
  row : Fin (2*c+q)

namespace Touch
variable {c m q n t : ℕ} {s : Array.Slot} {xs : List Array.Slot} (J : Touch c q)

def Matches (s : Array.Slot) (xs : List Array.Slot) :=
  J.hit.val = xs.length ∧ J.row.val = pin c s

def bit (m : ℕ) := J.hit.castAdd (spineSize m c q)
def cell (m : ℕ) (j : Fin (vertexSize m)) :=
  Fin.natAdd (2*c*q) (finProdFinEquiv (J.row,j))

theorem apart (j : Fin (vertexSize m)) : J.bit m ≠ J.cell m j := by
  intro e
  have h := congrArg Fin.val e
  simp only [bit,cell,Fin.val_castAdd,Fin.val_natAdd] at h
  omega

def chosen (m : ℕ) : Fin (vertexSize m + 1) ↪ Fin (file m c q) where
  toFun := Fin.cons (α := fun _ => Fin (file m c q)) (J.bit m) (J.cell m)
  inj' := by
    intro i j h
    cases i using Fin.cases <;> cases j using Fin.cases <;>
      simp only [Fin.cons_zero,Fin.cons_succ] at h
    · rfl
    · exact (J.apart _ h).elim
    · exact (J.apart _ h.symm).elim
    · rw [cell,cell] at h
      have eq := finProdFinEquiv.injective (Fin.natAdd_injective _ _ h)
      exact congrArg Fin.succ (congrArg Prod.snd eq)

theorem bit_at : J.chosen m 0 = J.bit m := by simp only [chosen,Function.Embedding.coeFn_mk,Fin.cons_zero]

theorem cell_at (i : Fin (vertexSize m)) : J.chosen m i.succ = J.cell m i := by
  simp only [chosen,Function.Embedding.coeFn_mk,Fin.cons_succ]

theorem zero (matchSlot : J.Matches s xs) (x : Bits (file m c q)) :
    clear s xs x ∘ J.chosen m = fun _ => false := by
  funext i
  cases i using Fin.cases with
  | zero => rw [Function.comp_apply,bit_at,bit,clear,Fin.append_left,if_pos matchSlot.1]
  | succ i =>
    erw [Function.comp_apply,cell_at,cell,clear,Fin.append_right,Binary.field_at,
      if_pos matchSlot.2]

theorem away (matchSlot : J.Matches s xs) (x : Bits (file m c q)) :
    SameOutside (J.chosen m) (clear s xs x) x := by
  intro j off
  cases j using Fin.addCases with
  | left i =>
    have ne : i.val ≠ xs.length := by
      intro e
      have f : J.hit = i := Fin.ext (matchSlot.1.trans e.symm)
      exact off ⟨0,by rw [bit_at,bit,f]⟩
    rw [clear,Fin.append_left,if_neg ne]
  | right i =>
    obtain ⟨⟨k,l⟩,rfl⟩ := finProdFinEquiv.surjective i
    have ne : k.val ≠ pin c s := by
      intro e
      have f : J.row = k := Fin.ext (matchSlot.2.trans e.symm)
      exact off ⟨l.succ,by rw [cell_at,cell,f];rfl⟩
    rw [clear,Fin.append_right,Binary.field_at,if_neg ne]

def target (m n t : ℕ) : Fin (vertexSize m+1) ↪ Fin (n+(t+file m c q)) where
  toFun i := Fin.natAdd n (Fin.natAdd t (J.chosen m i))
  inj' := (Fin.natAdd_injective _ _).comp ((Fin.natAdd_injective _ _).comp (J.chosen m).injective)

theorem read (h : Bits t) (data : Bits n) (x : Bits (file m c q)) :
    string h data x ∘ J.target m n t = x ∘ J.chosen m := by
  funext i
  simp only [string,target,Function.comp_apply,Function.Embedding.coeFn_mk,Fin.append_right]

theorem fixed (matchSlot : J.Matches s xs) (h : Bits t) (data : Bits n) (x : Bits (file m c q)) :
    SameOutside (J.target m n t) (string h data (clear s xs x)) (string h data x) := by
  intro i off
  cases i using Fin.addCases with
  | left i => simp only [string,Fin.append_left]
  | right i =>
    cases i using Fin.addCases with
    | left i => simp only [string,Fin.append_right,Fin.append_left]
    | right i =>
      simp only [string,Fin.append_right]
      exact J.away matchSlot x i (fun ⟨j,e⟩ => off ⟨j,by rw [← e];rfl⟩)

end Touch
end Fourier.Staircase.Exchange.OpenRun.Padding
