import Fourier.BenesIntervals

/-!
# The two child permutations of an arbitrary Beneš routing

After applying the input switches and reading backward through the
output switches, the desired permutation preserves parity. Restrict
it to either parity class and take pair indices. The two resulting
arrays are permutations on the true, unpadded child widths.
-/

noncomputable section
namespace Fourier.Benes
open Young Equiv

def count (n : ℕ) (c : Bool) := if c then n/2 else (n+1)/2

variable {n : ℕ} (g : GroupN n)

def lane (c : Bool) (i : Fin (count n c)) : Fin n :=
  ⟨2*i.val + c.toNat,by
    have h := i.isLt
    cases c <;> simp [count] at * <;> omega⟩

theorem lane_pair (c : Bool) (i : Fin (count n c)) : (lane c i).val/2 = i.val := by
  simp only [lane]
  cases c <;> simp
  omega

theorem lane_color (c : Bool) (i : Fin (count n c)) : (lane c i).val%2 = c.toNat := by
  simp only [lane]
  cases c <;> simp

theorem lane_fit (c : Bool) (i : Fin n) (e : i.val%2 = c.toNat) : i.val/2 < count n c := by
  cases c <;> simp [count] at * <;> omega

def arranged := (output_good g).bank * g * (input_good g).bank⁻¹

theorem trace (i : Fin n) :
    arranged g ((input_good g).bank i) = (output_good g).bank (g i) := by
  simp [arranged]

theorem preserves (i : Fin n) : (arranged g i).val%2 = i.val%2 := by
  obtain ⟨i,rfl⟩ := (input_good g).bank.surjective i
  rw [trace,Good.bank_at,Good.bank_at,Good.color,Good.color,output,Equiv.symm_apply_apply]

def idx (c : Bool) (i : Fin (count n c)) : Fin (count n c) :=
  ⟨(arranged g (lane c i)).val/2,lane_fit c _ ((preserves g _).trans (lane_color c i))⟩

theorem follows (c : Bool) (i : Fin (count n c)) :
    arranged g (lane c i) = lane c (idx g c i) := by
  have e := (preserves g _).trans (lane_color c i)
  apply Fin.ext
  change (arranged g (lane c i)).val = 2*((arranged g (lane c i)).val/2) + c.toNat
  omega

theorem idx_inj (c : Bool) : Function.Injective (idx g c) := by
  intro i j eq
  have h := (arranged g).injective ((follows g c i).trans
    ((congrArg (lane c) eq).trans (follows g c j).symm))
  exact Fin.ext (by rw [← lane_pair c i,h,lane_pair])

def child (c : Bool) : GroupN (count n c) :=
  Equiv.ofBijective (idx g c) (Finite.injective_iff_bijective.mp (idx_inj g c))

def upperChild : GroupN ((n+1)/2) := child g false
def lowerChild : GroupN (n/2) := child g true

theorem follows_child (c : Bool) (i : Fin (count n c)) :
    arranged g (lane c i) = lane c (child g c i) := follows g c i

theorem pair_index (i : Fin n) : i.val/2 < count n (input g i) := by
  have h := lane_fit _ _ ((input_good g).color i)
  rwa [Good.pair] at h

theorem child_at (i : Fin n) :
    (child g (input g i) ⟨i.val/2,pair_index g i⟩).val = (g i).val/2 := by
  have eq : lane (input g i) ⟨i.val/2,pair_index g i⟩ = (input_good g).bank i := rfl
  have step := follows_child g (input g i) ⟨i.val/2,pair_index g i⟩
  rw [eq,trace] at step
  rw [← lane_pair,← step,Good.bank_at,Good.pair]

end Fourier.Benes
