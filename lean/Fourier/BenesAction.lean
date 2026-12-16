import Fourier.BenesGather

/-!
# Exact Beneš routing identity

Trace a real edge through the gather, two consecutive child
intervals, and the inverse gather. The output switch array is
computed from the original permutation, independently of any
amplitude being transformed.
-/

noncomputable section
namespace Fourier.Benes
open Young Equiv

variable {n : ℕ} (g : GroupN n)

def top := put 0 (by omega : 0+(n+1)/2 ≤ n) (upperChild g)
def bottom := put ((n+1)/2) (by omega : (n+1)/2+n/2 ≤ n) (lowerChild g)

theorem upper_slot (i : Fin ((n+1)/2)) : (gather n (lane false i)).val = i.val := by
  rw [gather_at,lane_color,lane_pair]
  rfl

theorem lower_slot (i : Fin (n/2)) :
    (gather n (lane true i)).val = (n+1)/2+i.val := by
  rw [gather_at,lane_color,lane_pair]
  rfl

theorem gathered (i : Fin n) :
    bottom g (top g (gather n i)) = gather n (arranged g i) := by
  apply Fin.ext
  by_cases e : i.val%2 = 0
  · let j : Fin ((n+1)/2) := ⟨i.val/2,by omega⟩
    have eq : i = lane false j := Fin.ext (by simp [lane,j];omega)
    rw [eq,follows_child,upper_slot]
    have hx : (top g (gather n (lane false j))).val = (upperChild g j).val := by
      rw [top,put_inside _ _ _ j (by rw [upper_slot,zero_add]),zero_add]
    rw [bottom,put_outside _ _ _ (Or.inl (hx.trans_lt (upperChild g j).isLt)),hx]
    rfl
  · let j : Fin (n/2) := ⟨i.val/2,by omega⟩
    have eq : i = lane true j := Fin.ext (by simp [lane,j];omega)
    rw [eq,follows_child,lower_slot]
    rw [top,put_outside _ _ _ (Or.inr (by rw [lower_slot];omega)),
      bottom,put_inside _ _ _ j (lower_slot j)]
    rfl

theorem route :
    (Good.layers (output g) (n/2))⁻¹ *
      ((gather n)⁻¹ * (bottom g * (top g * (gather n * Good.layers (input g) (n/2))))) = g := by
  rw [(input_good g).realized,(output_good g).realized]
  apply Equiv.ext
  intro i
  simp [gathered,trace]

theorem trivial (small : n < 2) : (1 : GroupN n) = g := by
  apply Equiv.ext
  intro i
  apply Fin.ext
  omega

end Fourier.Benes
