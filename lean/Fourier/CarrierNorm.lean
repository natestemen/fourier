import Fourier.CarrierNatural

/-!
# Norm preservation throughout carrier extraction

The group preparation and exposure preserve all inner products. Relabeling
the saved table index is a permutation on the joint alphabet. Finally the
shared group register is exactly uniform again, so its removal preserves
the full ambient inner product, even with nonorthogonal copies.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Carrier.Circuit
open Young Contents

variable {n : ℕ} {X M Z : Type} [Fintype X] [Fintype M] [Fintype Z]

def ip (v w : X → ℂ) := ∑ x, conj (v x) * w x
def pairIP (v w : M → X → ℂ) := ∑ a, ip (v a) (w a)
def tripleIP (v w : M → X → Z → ℂ) := ∑ a, pairIP (v a) (w a)

def UnitaryAction (D : Action n X) := ∀ g v w, ip (D g v) (D g w) = ip v w

theorem put_ip (a : M) (v w : X → ℂ) :
    pairIP (put a v) (put a w) = ip v w := by
  rw [pairIP,Fintype.sum_eq_single a]
  · simp [put]
  · intro b ne
    simp [put,ne,ip]

theorem uniform_ip (n : ℕ) (v w : M → X → ℂ) :
    tripleIP (uniform n v) (uniform n w) = pairIP v w := by
  refine Finset.sum_congr rfl fun a _ => Finset.sum_congr rfl fun x _ => ?_
  have e : conj (flat n) = flat n := by simp [flat]
  simp only [ip,uniform,map_mul,e,Finset.sum_const,Finset.card_univ,nsmul_eq_mul]
  calc
    _ = (Fintype.card (GroupN n) : ℂ) * (flat n * flat n) * (conj (v a x) * w a x) := by ring
    _ = _ := by rw [normalized, one_mul]

variable {D : Action n X}

theorem expose_ip (h : UnitaryAction D) (v w : M → X → GroupN n → ℂ) :
    tripleIP (expose D v) (expose D w) = tripleIP v w := by
  refine Finset.sum_congr rfl fun a _ => ?_
  unfold pairIP ip
  have step (x : X) := Young.parseval
    (fun g => D g (fun y => v a y g) x) (fun g => D g (fun y => w a y g) x)
  refine (Finset.sum_congr rfl fun x _ => step x).trans ?_
  rw [Finset.sum_comm, Finset.sum_comm (s := Finset.univ (α := X))]
  exact Finset.sum_congr rfl fun g _ => h g (fun x => v a x g) (fun x => w a x g)

def addressPerm (π : Reindex n M) (X : Type) : Equiv.Perm (M × X × Label n) where
  toFun z :=
    let u := (π z.2.2.1).symm (z.1,z.2.2.2.2)
    (u.1,z.2.1,⟨z.2.2.1,z.2.2.2.1,u.2⟩)
  invFun z :=
    let u := π z.2.2.1 (z.1,z.2.2.2.2)
    (u.1,z.2.1,⟨z.2.2.1,z.2.2.2.1,u.2⟩)
  left_inv := by rintro ⟨a,x,μ,i,j⟩; simp
  right_inv := by rintro ⟨a,x,μ,i,j⟩; simp

theorem relabel_ip (π : Reindex n M) (v w : M → X → Label n → ℂ) :
    tripleIP (relabel π v) (relabel π w) = tripleIP v w := by
  have h := Equiv.sum_comp (addressPerm π X)
    (fun z => conj (v z.1 z.2.1 z.2.2) * w z.1 z.2.1 z.2.2)
  simp only [Fintype.sum_prod_type] at h
  exact h

theorem shift_ip (law : Law D) (h : UnitaryAction D) (π : Reindex n M) (v w : M → X → ℂ) :
    pairIP (shift D π v) (shift D π w) = pairIP v w := by
  rw [← uniform_ip n,← decoupled D π law,← decoupled D π law,← expose_ip h,
    change, change, LinearEquiv.apply_symm_apply, LinearEquiv.apply_symm_apply,
    relabel_ip,expose_ip h,uniform_ip]

theorem swapIndex_ip (law : Law D) (h : UnitaryAction D) (π : Reindex n Unit) (v w : X → ℂ) :
    ip (swapIndex D π v) (swapIndex D π w) = ip v w := by
  rw [← put_ip (), single, single, shift_ip law h, put_ip]

end Fourier.Carrier.Circuit
