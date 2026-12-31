import Fourier.StaircaseCauchySheet

/-!
# Coherent alignment by the live row count

The first band remains fixed. The second one shifts towards higher
addresses by the little-endian header, with zeros entering at the
left. Both bands may contain many distinct fields. A single pass
per header bit handles them all.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact
open CliffordT.Boolean CliffordT.Boolean.Arithmetic

abbrev Bands (N : ℕ) (α : Type) := Bool × Fin N × α

namespace Barrel
variable {N n m : ℕ} {α : Type}
open Form

def back (i : Fin N) (k : ℕ) : Fin N := ⟨i.val-k,by omega⟩

def shift (k : ℕ) (v : Bands N α → Bool) : Bands N α → Bool :=
  fun p => if p.1 then
    if k ≤ p.2.1.val then v (true,back p.2.1 k,p.2.2) else false
  else v p

theorem zero (v : Bands N α → Bool) : shift 0 v = v := by
  funext ⟨b,i,j⟩
  have e : back i 0 = i := Fin.ext (Nat.sub_zero _)
  cases b <;> simp [shift,e]

theorem twice (k l : ℕ) (v : Bands N α → Bool) :
    shift l (shift k v) = shift (k+l) v := by
  funext ⟨b,i,j⟩
  cases b
  · rfl
  have e : back (back i l) k = back i (k+l) := Fin.ext (by simp [back]; omega)
  simp only [shift,if_true,e]
  have u : (back i l).val = i.val-l := rfl
  split_ifs <;> first | rfl | omega

def route (u : Fin n) (k : ℕ) (p : Bands N α) : Form (Fin n ⊕ Bands N α) :=
  if p.1 then
    select (.pin (.inl u))
      (if k ≤ p.2.1.val then .pin (.inr (true,back p.2.1 k,p.2.2)) else .lit false)
      (.pin (.inr p))
  else .pin (.inr p)

theorem route_cost (u : Fin n) (k : ℕ) (p : Bands N α) : (route u k p).gates ≤ 3 := by
  rw [route]
  split_ifs <;> first | exact le_rfl | exact Nat.zero_le _

theorem route_read (u : Fin n) (k : ℕ) (x : Bits n) (v : Bands N α → Bool) :
    (fun p => (route u k p).eval (Sum.elim x v)) = if x u then shift k v else v := by
  funext ⟨b,i,j⟩
  cases b <;> cases h : x u <;> by_cases e : k ≤ i.val <;> simp [route,shift,h,e]

variable (e : Bands N α ≃ Fin m) (p : Sheet n (Bands N α))

def run : (w : ℕ) → (Fin w → Fin n) → Sheet n (Bands N α)
  | 0, _ => p
  | w+1, addr =>
    let r := run w (addr ∘ Fin.castSucc)
    r.addInputs.step e (route (addr (Fin.last w)) (2^w))

theorem cost (w : ℕ) (addr : Fin w → Fin n) : (run e p w addr).size ≤ p.size+w*(m*3) := by
  induction w with
  | zero => simp [run]
  | succ w ih =>
    rw [run,Nat.succ_mul,← Nat.add_assoc]
    exact (Sheet.step_cost _ _ _ _ (route_cost _ _)).trans
      (Nat.add_le_add_right (ih _) _)

theorem aligned (w : ℕ) (addr : Fin w → Fin n) (x : Bits n) :
    (run e p w addr).read x = shift (Compare.value (x ∘ addr)) (p.read x) := by
  induction w with
  | zero => exact (zero _).symm
  | succ w ih =>
    let r := run e p w (addr ∘ Fin.castSucc)
    rw [run]
    refine (funext ((r.addInputs.step_read e (route (addr (Fin.last w)) (2^w))) x)).trans ?_
    rw [r.addInputs_read,route_read,value_last]
    have hr : r.read x = shift (Compare.value ((x ∘ addr) ∘ Fin.castSucc)) (p.read x) := ih _
    rw [hr]
    cases u : x (addr (Fin.last w)) <;> simp [Function.comp_apply,u,twice]

def layout (e : α ≃ Fin m) (N : ℕ) : Fin N × α ≃ Fin (N*m) :=
  (Equiv.prodCongr (Equiv.refl _) e).trans finProdFinEquiv

def bothBands (e : α ≃ Fin m) (N : ℕ) : Bands N α ≃ Fin (2*(N*m)) :=
  (Equiv.prodCongr finTwoEquiv.symm (layout e N)).trans finProdFinEquiv

def merge (ij : Fin N × α) : Form (Bands N α) :=
  plus (.pin (false,ij)) (.pin (true,ij))

def join (order : α ≃ Fin m) {w : ℕ} (addr : Fin w → Fin n) :=
  (run (bothBands order N) p w addr).step (layout order N) merge

theorem join_read (order : α ≃ Fin m) {w : ℕ} (addr : Fin w → Fin n)
    (x : Bits n) (i : Fin N) (j : α) :
    (join p order addr).read x (i,j) =
    (p.read x (false,i,j) ^^
      (if Compare.value (x ∘ addr) ≤ i.val then
        p.read x (true,back i (Compare.value (x ∘ addr)),j) else false)) := by
  rw [join,Sheet.step_read,aligned,merge,Form.eval_plus,Form.eval_pin,Form.eval_pin]
  rfl

theorem join_cost (order : α ≃ Fin m) {w : ℕ} (addr : Fin w → Fin n) :
    (join p order addr).size ≤ p.size + w*(2*(N*m)*3) + N*m := by
  apply (Sheet.step_cost _ _ _ 1 (fun _ => le_rfl)).trans
  rw [Nat.mul_one]
  exact Nat.add_le_add_right (cost _ _ _ _) _

end Barrel
end Compact
end Fourier.Staircase.Cauchy
