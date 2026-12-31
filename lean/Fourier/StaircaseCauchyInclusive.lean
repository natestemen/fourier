import Fourier.StaircaseCauchyScan
import Fourier.StaircaseCauchySheet

/-!
# Batched parity at arbitrary unsigned thresholds

Every request gets the low bit of the sum on all keys at most
its key, even in the presence of duplicate keys or requests.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Scan
open Comparator Gather Compact
variable {h n d k : ℕ} (B : Gather.Bank n k h d 1)

def last (h d k : ℕ) := endAt (2^(h+1)) (d+1+1) d (Comparator.sort (h+1) id) k

def result : Arithmetic.Frame n (last h d k) 1 :=
  collect (Gather.key d 1) (Gather.data d 1) _ (Comparator.sort (h+1) id) B.raw B.z

theorem price (h d k : ℕ) : last h d k ≤ k + 50*2^h*(h+1)^2*(d+2) := by
  refine le_trans ?_ (Gather.Bank.price h d 1 k)
  rw [last,size,Gather.Bank.last,Frame.resolve_size]
  linarith only [Nat.zero_le (2^(h+1)*d)]

theorem one_value (v : Bits 1) : Compare.value v = (v 0).toNat := by
  cases e : v 0 <;> simp [Compare.value,e]

theorem query (x : Bits n) (hz : B.tape.values x B.z = false)
    (ho : B.tape.values x B.one = true) (i : Fin (2^h)) :
    ((result B).bits x (ask i) 0).toNat ≡
      ∑ j : Fin (2^h), if Arithmetic.read B.tape (B.source j) x ≤
        Arithmetic.read B.tape (B.request i) x then
          (B.tape.values x (B.val j 0)).toNat else 0 [MOD 2] := by
  let head := Gather.key d 1
  let raw := B.raw.bits x
  let s := Comparator.sort (h+1) id
  have a : Frame.requested head (raw (ask i)) = true := by
    simp [head,raw,Frame.requested,Frame.bits,Gather.Bank.raw,Gather.key,push,ask,ho]
  have f : (route (Frame.key head) s raw).symm (ask i) < 2^(h+1) :=
    (route_lt_iff (Frame.key head) raw (sort_support (h+1) id) _).mp
      (by simp [s])
  have p := Earlier.original (Frame.primary head) (Frame.requested head)
    (Frame.payload (Gather.data d 1)) raw (sort_support (h+1) id)
    (by rw [Frame.packed]; exact sort_sorted _ _ Function.injective_id _)
    (B.empty x hz) (ask i) a
  rw [Frame.packed] at p
  rw [← one_value]
  refine (through head (Gather.data d 1) _ s B.raw B.z x hz _ f).trans ?_
  dsimp only [raw,head] at p ⊢
  unfold s
  rw [p,B.request_primary]
  unfold Nat.ModEq
  apply congrArg (· % 2)
  symm
  have inj : Function.Injective (src (h := h)) := by
    intro u v t
    exact Fin.ext (congrArg (@Fin.val (2^(h+1))) t)
  refine Fintype.sum_of_injective (src (h := h)) inj _ _ ?_ ?_
  · intro j hj
    have lo : 2^h ≤ j.val := by
      by_contra! e
      exact hj ⟨⟨j,e⟩,Fin.ext rfl⟩
    have lt : j.val < 2^h * 2 := j.isLt.trans_eq (pow_succ _ _)
    let t : Fin (2^h) := ⟨j-2^h,by omega⟩
    have eq : j = ask t := Fin.ext (Nat.add_sub_of_le lo).symm
    rw [eq,B.request_value x hz]
    simp
  · intro j
    rw [B.source_primary,B.source_data]
    simp only [Int.ofNat_le,Arithmetic.read,one_value,Function.comp_apply]
    rfl

def sheet (hz : ∀ x, B.tape.values x B.z = false)
    (ho : ∀ x, B.tape.values x B.one = true) : Sheet n (Fin (2^h)) :=
  let l : k ≤ last h d k := ge _ _ _ _ _
  let kept' : Keeps B.tape (result B).tape :=
    kept (Gather.key d 1) (Gather.data d 1) _ (Comparator.sort (h+1) id) B.raw B.z
  ⟨_, (result B).tape,
    ⟨fun i => (result B).reg (ask i) 0,fun b => lift l (if b then B.one else B.z), by
      intro x b
      rw [kept'.use]
      cases b
      · exact hz x
      · exact ho x⟩⟩

end Scan
end Cuts
end Fourier.Staircase.Cauchy
