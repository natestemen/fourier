import Fourier.SeedTransfer

/-!
# Active key wires and untouched fields

Randomize the low bank only. The sentinel, ordered data and all
reserved work registers have exactly the same values on each seed.
-/

noncomputable section
open scoped Classical
namespace Fourier.CliffordT.Antisym
open Boolean Arithmetic Transfer Exterior Exterior.Seed
variable {h w : ℕ}

def position (i : Fin (2^h)) (j : Fin w) : Fin (width h w) :=
  ((finProdFinEquiv (i.castSucc,j)).castAdd (bank h w)).castSucc

def slot (h w : ℕ) : Fin (2^h*w) ↪ Fin (width h w) where
  toFun r := position (finProdFinEquiv.symm r).1 (finProdFinEquiv.symm r).2
  inj' := by
    intro x y eq
    apply finProdFinEquiv.symm.injective
    unfold position at eq
    have t := finProdFinEquiv.injective
      (Fin.castAdd_injective _ _ (Fin.castSucc_injective _ eq))
    exact Prod.ext (Fin.castSucc_injective _ (Prod.mk.inj t).1) (Prod.mk.inj t).2

def random (h w : ℕ) : Fin (2^h*w) ↪ Fin (wires h w) where
  toFun i := (slot h w i).castLE (by unfold wires; omega)
  inj' := fun i j p => (slot h w).injective (Fin.ext (congrArg (Fin.val (n := wires h w)) p))

theorem at_position (i : Fin (2^h)) (j : Fin w) :
    slot h w (finProdFinEquiv (i,j)) = position i j := by simp only [slot,
    Function.Embedding.coeFn_mk,Equiv.symm_apply_apply]

theorem key_bit (x y : Labels h w) (i : Fin (2^h)) (j : Fin w) :
    first x y (random h w (finProdFinEquiv (i,j))) = Digit.binary w (x i).val j := by
  refine (layout_input (c := scratch h w) (packed x y) (Involution.zero (width h w))
    (slot h w (finProdFinEquiv (i,j)))).trans ?_
  rw [at_position]
  simp only [position,packed,pack,bank,Fin.snoc_castSucc,Fin.append_left,Transfer.bits,
    Equiv.symm_apply_apply,padded,Fin.val_castSucc,dif_pos i.isLt]

theorem same_packed (x x' y : Labels h w) :
    SameOutside (slot h w) (packed x y) (packed x' y) := by
  intro i no
  unfold width at i
  cases i using Fin.lastCases with
  | last => simp only [packed,pack,Fin.snoc_last]
  | cast j =>
    cases j using Fin.addCases with
    | right t => simp only [packed,pack,Fin.snoc_castSucc,Fin.append_right]
    | left t =>
      obtain ⟨⟨i,j⟩,rfl⟩ := (finProdFinEquiv (m := 2^h+1) (n := w)).surjective t
      cases i using Fin.lastCases with
      | cast i => exact (no ⟨_,at_position i j⟩).elim
      | last =>
        simp only [packed,pack,bank,Fin.snoc_castSucc,Fin.append_left,Transfer.bits,
          Equiv.symm_apply_apply,padded,Fin.val_last,lt_self_iff_false,↓reduceDIte]

theorem outside (x x' y : Labels h w) : SameOutside (random h w) (first x y) (first x' y) := by
  intro i no
  by_cases hi : i.val < width h w
  · let j : Fin (width h w) := ⟨i.val,hi⟩
    have e : ¬∃ r, slot h w r = j := by
      rintro ⟨r,hr⟩
      exact no ⟨r,Fin.ext (congrArg (Fin.val (n := width h w)) hr)⟩
    unfold first layout
    rw [dif_pos hi,dif_pos hi]
    exact same_packed x x' y j e
  · simp [first,layout,hi]

def read (h w : ℕ) (z : Bits (wires h w)) : Labels h w :=
  fun i => ⟨Compare.value (fun j => z (random h w (finProdFinEquiv (i,j)))),Compare.value_lt _⟩

theorem onto (x y : Labels h w) (z : Bits (wires h w)) (same : SameOutside (random h w) (first x y) z) :
    ∃ a, z = first a y := by
  let a := read h w z
  have out : SameOutside (random h w) z (first a y) :=
    fun j off => (same j off).symm.trans (outside x a y j off)
  refine ⟨a,(out.eq_iff _).mpr ?_⟩
  funext r
  obtain ⟨⟨i,j⟩,rfl⟩ := (finProdFinEquiv (m := 2^h) (n := w)).surjective r
  simp only [Function.comp_apply,key_bit]
  have e : (fun j => z (random h w (finProdFinEquiv (i,j)))) = Digit.binary w (a i).val :=
    Digit.value_injective (Digit.binary_value w _ (a i).isLt).symm
  exact congrFun e j

theorem blank (y : Labels h w) (r : Fin (2^h*w)) :
    first (fun _ => 0) y (random h w r) = false := by
  obtain ⟨⟨i,j⟩,rfl⟩ := (finProdFinEquiv (m := 2^h) (n := w)).surjective r
  rw [key_bit]
  have a : Digit.binary w 0 = (fun _ => false) := by
    apply Digit.value_injective
    rw [Digit.binary_value _ _ (by positivity)]
    simp [value_sum]
  exact congrFun a j

end Fourier.CliffordT.Antisym
