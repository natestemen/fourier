import Fourier.StaircaseSwitchExact
import Fourier.BankEncoding

/-!
# Physical controlled adjacent switch on a Young tableau

The control may be any wire in the retained register. The remaining
data are the two binary box coordinates for each label, in label order.
No table of axial distances is supplied to the circuit.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Switch.Table
open CliffordT Contents Young Synthesis
open RectangleSchedule.UnitGrid.Chunks.Binary

variable {r N : ℕ} (n : ℕ) (c : Fin r) {i j : Fin N}

def boxWord (x : Bits r) (v : Fin N → Cell) : Bits (r + width n N) :=
  Fin.append x (fields fun a => pair n (v a))

def addr (r : ℕ) (i : Fin N) :
    Fin (sizeBits n + sizeBits n) ↪ Fin (r + width n N) where
  toFun k := Fin.natAdd r (finProdFinEquiv (i,k))
  inj' := by
    intro a b e
    have h : finProdFinEquiv (i,a) = finProdFinEquiv (i,b) := by
      apply Fin.ext
      exact Nat.add_left_cancel (n := r) (congrArg Fin.val e)
    exact (Prod.mk.inj (finProdFinEquiv.injective h)).2

def device (ij : i.val + 1 = j.val) : Pair (r + width n N) (sizeBits n) where
  left := addr n r i
  right := addr n r j
  apart k l := by
    have ne : i ≠ j := by intro h; subst j; omega
    intro e
    have h : finProdFinEquiv (i,k) = finProdFinEquiv (j,l) := by
      apply Fin.ext
      exact Nat.add_left_cancel (n := r) (congrArg Fin.val e)
    exact ne (Prod.mk.inj (finProdFinEquiv.injective h)).1
  enable := c.castAdd _
  left_free k := by simp only [ne_eq,Fin.ext_iff,addr,Function.Embedding.coeFn_mk,
    Fin.val_castAdd,Fin.val_natAdd]; omega
  right_free k := by simp only [ne_eq,Fin.ext_iff,addr,Function.Embedding.coeFn_mk,
    Fin.val_castAdd,Fin.val_natAdd]; omega

variable (ij : i.val + 1 = j.val)

theorem at_box (x : Bits r) (v : Fin N → Cell) (i : Fin N)
    (k : Fin (sizeBits n + sizeBits n)) :
    boxWord n x v (addr n r i k) = pair n (v i) k := by
  simp [boxWord,addr,field_at]

theorem exchanged (x : Bits r) (v : Fin N → Cell) :
    (device n c ij).Exchanged (boxWord n x v) (boxWord n x (v ∘ Equiv.swap i j)) := by
  constructor
  · intro k
    change boxWord n x _ (addr n r i k) = boxWord n x v (addr n r j k)
    rw [at_box,at_box,Function.comp_apply,Equiv.swap_apply_left]
  · intro k
    change boxWord n x _ (addr n r j k) = boxWord n x v (addr n r i k)
    rw [at_box,at_box,Function.comp_apply,Equiv.swap_apply_right]
  · intro k left right
    cases k using Fin.addCases with
    | left k => simp [boxWord]
    | right k =>
      obtain ⟨⟨l,h⟩,rfl⟩ := finProdFinEquiv.surjective k
      have li : l ≠ i := by rintro rfl; exact left h rfl
      have lj : l ≠ j := by rintro rfl; exact right h rfl
      change boxWord n x _ (addr n r l h) = boxWord n x v (addr n r l h)
      rw [at_box,at_box,Function.comp_apply,Equiv.swap_apply_of_ne_of_ne li lj]

private theorem number_value {a : ℕ} (ha : a ≤ n) : Boolean.Compare.value (number n a) = a := by
  apply Digit.binary_value
  unfold sizeBits
  rw [pow_add]
  have := Layout.ceilLog_cover (n+1)
  omega

variable {μ : Shape N}

theorem axial (cap : N ≤ n) (x : Bits r) (T : Tableau μ) :
    (device n c ij).delta (boxWord n x T.box) = T.content j - T.content i := by
  have lo (a : Fin N) :
      boxWord n x T.box ∘ (fun k : Fin (sizeBits n) => addr n r a (k.castAdd (sizeBits n))) =
        number n (T.box a).1 := by funext k; simp [at_box,pair]
  have hi (a : Fin N) :
      boxWord n x T.box ∘ (fun k : Fin (sizeBits n) => addr n r a (k.natAdd (sizeBits n))) =
        number n (T.box a).2 := by funext k; simp only [Function.comp_apply,at_box,pair,Fin.append_right]
  have ok (a : Fin N) : Fits n (T.box a) := boxes_fit cap ⟨μ,T⟩ a
  simp only [Pair.delta,Wires.cross,Wires.other,Pair.ports,device,lo,hi,
    number_value n (ok i).1,number_value n (ok i).2,
    number_value n (ok j).1,number_value n (ok j).2,Tableau.content]
  omega

include ij in
private theorem combination {E : Type} [AddCommMonoid E] [Module ℂ E]
    (T : Tableau μ) (v : (Fin N → Cell) → E) :
    (∑ S : Tableau μ, (generator μ i j S T : ℂ) • v S.box) =
      (((Word.gap i j (eigen μ T))⁻¹ : ℝ) : ℂ) • v T.box +
      (Word.mix (Word.gap i j (eigen μ T)) : ℂ) • v (T.box ∘ Equiv.swap i j) := by
  have sym (S : Tableau μ) : generator μ i j S T = generator μ i j T S :=
    congrArg (fun M : Matrix _ _ ℝ => M T S) (Young.symmetric μ i j)
  simp_rw [sym]
  simp only [generator,Matrix.of_apply,Complex.ofReal_add,apply_ite Complex.ofReal,
    Complex.ofReal_zero,add_smul,ite_smul,zero_smul,Finset.sum_add_distrib]
  by_cases h : T.box i < T.box j
  · simp [Young.blocked ij T h]
  · simp_rw [← Young.exchange_word T ij h,(Young.eigen_injective μ).eq_iff]
    simp only [Finset.sum_ite_eq,Finset.sum_ite_eq',Finset.mem_univ,if_true]
    rfl

def record (t : ℕ) (x : Bits r) (v : Fin N → Cell) :=
  ket (Pair.tape (sizeBits n) t) (boxWord n x v) false

/-- Keeping the device and encoding explicit avoids reducing the arithmetic
program when these columns are extended to a bank. -/
def Column {d : ℕ} (i j : Fin N) (U : Rotation.Unitary d)
    (z : Bits r → (A : Shape N) → Tableau A → State d) (x : Bits r) (T : Tableau μ) : Prop :=
  U (z x μ T) =
    if x c then ∑ S : Tableau μ, (generator μ i j S T : ℂ) • z x μ S else z x μ T

include ij in
theorem controlled (K : Routine) (t : ℕ) (cap : N ≤ n) (x : Bits r) (T : Tableau μ) :
    Column c i j ((device n c ij).exactGate t) (fun z _ S => record n t z S.box) x T := by
  simp only [Column]
  have nz : (device n c ij).delta (boxWord n x T.box) ≠ 0 := by
    rw [axial n c ij cap]
    exact sub_ne_zero.mpr (T.close_ne (by omega) (by omega))
  have en : boxWord n x T.box (device n c ij).enable = x c := Fin.append_left _ _ _
  rw [record,(device n c ij).basis K t (exchanged n c ij x T.box) nz,en,axial n c ij cap]
  cases hx : x c
  · simp [Pair.diag,Pair.off]
  · rw [if_pos rfl,combination ij T (record n t x)]
    simp only [record,Pair.diag,Pair.off,Word.gap,eigen,Int.cast_sub,if_true]

end Fourier.Staircase.Switch.Table
