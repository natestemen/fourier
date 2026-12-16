import Fourier.SecondarySites

/-!
# Naturality of changes at transported slots

Every trace sends each current interval to the new interval
in increasing order. On that entire subgroup the ambient action
intertwines the two physical carrier actions. In particular the
seed index is changed directly at its new location.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Benes Equiv Contents.Reading.Bank Carrier.Circuit

variable {N a b n : ℕ} {w : Slot → ℕ} {x : Slot} {xs ys : List Slot} {ms : List Move}

theorem put_natural (ha : a+n ≤ N) (hb : b+n ≤ N) (p : GroupN N)
    (move : ∀ (i : Fin N) (k : Fin n), i.val = a+k.val → (p i).val = b+k.val)
    (g : GroupN n) : Benes.put b hb g * p = p * Benes.put a ha g := by
  apply Equiv.ext
  intro i
  rw [Perm.mul_apply,Perm.mul_apply]
  by_cases out : i.val < a ∨ a+n ≤ i.val
  · rw [put_outside ha _ _ out]
    apply put_outside
    by_contra! inside
    let k : Fin n := ⟨(p i).val-b,by omega⟩
    let r : Fin N := ⟨a+k.val,by omega⟩
    have eq : r = i := p.injective (Fin.ext ((move r k rfl).trans (by dsimp [k];omega)))
    have e : a+k.val = i.val := congrArg Fin.val eq
    omega
  · let k : Fin n := ⟨i.val-a,by omega⟩
    have eq : i.val = a+k.val := by dsimp [k];omega
    apply Fin.ext
    rw [put_inside hb g (p i) k (move i k eq),move _ (g k) (put_inside ha g i k eq)]

theorem Trace.embed_natural (h : Trace xs ms ys) (nd : ys.Nodup)
    (fit : a + width w xs ≤ N) (x : Slot) (g : GroupN (w x)) :
    embed N a w ys x g * (run N w a ms).perm =
      (run N w a ms).perm * embed N a w xs x g := by
  by_cases hx : x ∈ xs
  · have hy := h.perm.mem_iff.mp hx
    have fit' : a + width w ys ≤ N := by rwa [← width_perm w h.perm]
    rw [embed_mem hx fit,embed_mem hy fit']
    apply put_natural
    intro i k eq
    have f : Loc w x k a xs i.val := by rw [eq];exact start_loc hx w a _
    exact (h.transport fit i k.isLt f).unique (start_loc hy w a _) nd
  · have hy : x ∉ ys := mt h.perm.mem_iff.mpr hx
    rw [embed,embed,dif_neg (fun e => hy e.1),dif_neg (fun e => hx e.1)]
    change 1 * _ = _ * 1
    rw [one_mul,mul_one]

variable {X : Type} {D : Action N X}

theorem Trace.across (h : Trace xs ms ys) (nd : ys.Nodup)
    (fit : a + width w xs ≤ N) (law : Law D) (x : Slot) :
    Across (carriers D a w xs x) (carriers D a w ys x)
      (D (run N w a ms).perm).toLinearMap := by
  intro g v
  change D _ (D _ v) = D _ (D _ v)
  rw [law.mul,law.mul,h.embed_natural nd fit x g]

end Fourier.Secondary
