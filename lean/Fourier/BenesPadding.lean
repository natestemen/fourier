import Fourier.BenesColor
import Fourier.Prefix

/-!
# Computing the two colors for arbitrary lengths

Pad only the classical control calculation to the next even length.
The least key belongs to the dummy edge. Thus both unpaired real
edges use the upper child. No dummy appears in the resulting switch
or action registers.
-/

noncomputable section
namespace Fourier.Benes
open Young Equiv

variable {n : ℕ}

def size (n : ℕ) := n + n%2
def depth (n : ℕ) := Nat.clog 2 (n+1)
def real (i : Fin n) : Fin (size n) := i.castAdd (n%2)
def key (i : Fin (size n)) := if i.val < n then i.val+1 else 0

theorem depth_covers (n : ℕ) : Fintype.card (Fin (size n)) ≤ 2 ^ depth n := by
  rw [Fintype.card_fin]
  exact (show size n ≤ n+1 by unfold size;omega).trans (Nat.le_pow_clog (by decide : 1 < 2) _)

theorem key_injective : Function.Injective (@key n) := by
  intro i j h
  have hi := i.isLt
  have hj := j.isLt
  unfold size at hi hj
  rw [key,key] at h
  apply Fin.ext
  split_ifs at h <;> omega

def neighbor (i : Fin (size n)) : Fin (size n) :=
  ⟨if i.val%2 = 0 then i.val+1 else i.val-1,by
    have hi := i.isLt
    unfold size at hi ⊢
    split <;> omega⟩

theorem neighbor_twice (i : Fin (size n)) : neighbor (neighbor i) = i := by
  apply Fin.ext
  simp only [neighbor]
  split_ifs <;> omega

def inputs (n : ℕ) : Pairing (Fin (size n)) where
  mate := ⟨neighbor,neighbor,neighbor_twice,neighbor_twice⟩
  twice := neighbor_twice
  moves i := by
    change neighbor i ≠ i
    rw [Ne,Fin.ext_iff]
    simp only [neighbor]
    split <;> omega

theorem paired (i j : Fin n) (eq : i.val/2 = j.val/2) (ne : i ≠ j) :
    (inputs n).mate (real i) = real j := by
  change neighbor (real i) = real j
  apply Fin.ext
  simp only [neighbor,real,Fin.val_castAdd]
  split <;> omega

theorem dummy (i : Fin n) (last : n/2 ≤ i.val/2) :
    key ((inputs n).mate (real i)) = 0 := by
  change key (neighbor (real i)) = 0
  simp only [key,neighbor,real,Fin.val_castAdd]
  split_ifs <;> omega

variable (g : GroupN n)

def padded : GroupN (size n) := Prefix.embed g (n%2)

theorem padded_real (i : Fin n) : padded g (real i) = real (g i) := Prefix.embed_cast g _ i

theorem padded_dummy (i : Fin (size n)) (zero : key i = 0) : padded g i = i := by
  apply Prefix.embed_suffix
  rw [key] at zero
  split at zero <;> omega

def outputs : Pairing (Fin (size n)) where
  mate := ((padded g).trans (inputs n).mate).trans (padded g).symm
  twice i := by simp only [Equiv.trans_apply,Equiv.apply_symm_apply,(inputs n).twice,
    Equiv.symm_apply_apply]
  moves i e := (inputs n).moves (padded g i) (by
    simpa only [Equiv.trans_apply,Equiv.apply_symm_apply] using congrArg (padded g) e)

theorem output_at (i : Fin (size n)) :
    padded g ((outputs g).mate i) = (inputs n).mate (padded g i) :=
  Equiv.apply_symm_apply _ _

def low (i : Fin (size n)) : Prop :=
  (inputs n).low (outputs g) key (depth n) i

instance low_decide (i : Fin (size n)) : Decidable (low g i) := by
  unfold low Pairing.low
  infer_instance

structure Good (c : Fin n → Bool) : Prop where
  paired : ∀ i j, i.val/2 = j.val/2 → i ≠ j → c i ≠ c j
  single : ∀ i, n/2 ≤ i.val/2 → c i = false

def input (i : Fin n) : Bool := decide (low g (real i))
def output (j : Fin n) : Bool := input g (g.symm j)

theorem input_good : Good (input g) := by
  constructor
  · intro i j e ne
    have h : low g (real j) ↔ ¬low g (real i) := by
      rw [← paired i j e ne]
      exact (inputs n).opposite_s key (outputs g) key_injective _ _
    simp [input,h]
  · intro i last
    have a : low g ((inputs n).mate (real i)) :=
      (inputs n).unique_min key (outputs g) key_injective _ _ (dummy i last)
    have b : ¬low g (real i) :=
      ((inputs n).opposite_s key (outputs g) key_injective _ _).mp a
    exact decide_eq_false b

theorem output_good : Good (output g) := by
  constructor
  · intro i j e ne
    have eq : (outputs g).mate (real (g.symm i)) = real (g.symm j) := by
      apply (padded g).injective
      rw [output_at,padded_real,padded_real,Equiv.apply_symm_apply,Equiv.apply_symm_apply]
      exact paired _ _ e ne
    have h : low g (real (g.symm j)) ↔ ¬low g (real (g.symm i)) := by
      rw [← eq]
      exact (inputs n).opposite_t key (depth_covers n) (outputs g) key_injective _
    simp [output,input,h]
  · intro i last
    have zero := dummy i last
    have eq : (outputs g).mate (real (g.symm i)) = (inputs n).mate (real i) := by
      apply (padded g).injective
      rw [output_at,padded_real,Equiv.apply_symm_apply,padded_dummy g _ zero]
    have a : low g ((outputs g).mate (real (g.symm i))) :=
      (inputs n).unique_min key (outputs g) key_injective _ _ (eq.symm ▸ zero)
    have b : ¬low g (real (g.symm i)) :=
      ((inputs n).opposite_t key (depth_covers n) (outputs g) key_injective _).mp a
    exact decide_eq_false b

end Fourier.Benes
