import Fourier.BankEncoding
import Fourier.CircuitCode
import Fourier.TraceChannel

/-!
# External registers for the recursive Fourier transform

One size field and two arrays of `n` pairs of coordinates suffice for
the output. The common input tape starts with the size and the images
in one-line order. All coordinates and letters are zero based. Each
number occupies `sizeBits n` little-endian bits. The size distinguishes
padding from label zero. Only trailing work wires are discarded.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase
open Young CliffordT Observable
open RectangleSchedule.UnitGrid.Chunks.Binary

variable {n q d : ℕ}

def dataBits (n : ℕ) := sizeBits n + (width n n + width n n)

theorem dataBits_eq (n : ℕ) : dataBits n = (1 + 4*n) * sizeBits n := by
  unfold dataBits width
  ring

theorem dataBits_le (hn : 1 ≤ n) : dataBits n ≤ 5*n * sizeBits n := by
  rw [dataBits_eq]
  exact Nat.mul_le_mul_right _ (by omega)

/-- Append the work register to the data register in physical wire order. -/
def joinBits {a b : ℕ} (h : a ≤ b) : Bits (b-a) × Bits a ≃ Bits b :=
  ((Equiv.prodComm _ _).trans (Fin.appendEquiv a (b-a))).trans
    (Equiv.arrowCongr (finCongr (Nat.add_sub_of_le h)) (Equiv.refl Bool))

def blank (a : ℕ) : Bits a := fun _ => false

def pad {a b : ℕ} (h : a ≤ b) : Bits a ↪ Bits b where
  toFun x := joinBits h (blank _,x)
  inj' := fun _ _ e => (Prod.mk.inj ((joinBits h).injective e)).2

def oneLine (n : ℕ) (g : GroupN d) : Bits (n * sizeBits n) :=
  fields fun i : Fin n => number n (if h : i.val < d then (g ⟨i.val,h⟩).val else 0)

theorem oneLine_injective (small : d ≤ n) :
    Function.Injective (oneLine (d := d) n) := by
  intro g f e
  apply Equiv.ext
  intro i
  apply Fin.ext
  apply number_inj ((g i).isLt.le.trans small) ((f i).isLt.le.trans small)
  have hi := congrFun (fields_inj e) (i.castLE small)
  simpa only [Fin.val_castLE,dif_pos i.isLt] using hi

theorem oneLine_fits (n : ℕ) : n * sizeBits n ≤ width n n + width n n := by
  exact le_trans (Nat.mul_le_mul_left n (Nat.le_add_right _ _)) (Nat.le_add_right _ _)

def inputData (n : ℕ) : Input n Unit ↪ Bits (dataBits n) where
  toFun i := Fin.append (number n i.1.1.val) (pad (oneLine_fits n) (oneLine n i.1.2))
  inj' := by
    rintro ⟨⟨d,g⟩,⟨⟩⟩ ⟨⟨e,f⟩,⟨⟩⟩ h
    obtain ⟨hs,he⟩ := pieces h
    have eq := Fin.ext (number_inj (Nat.le_of_lt_succ d.isLt) (Nat.le_of_lt_succ e.isLt) hs)
    subst e
    have gf : g = f := oneLine_injective (Nat.le_of_lt_succ d.isLt)
      ((pad (oneLine_fits n)).injective he)
    subst f
    rfl

def tableaux (n : ℕ) (l : Label d) : Bits (width n n + width n n) :=
  Fin.append (array n n l.2.1.box) (array n n l.2.2.box)

theorem tableaux_injective (small : d ≤ n) :
    Function.Injective (tableaux (d := d) n) := by
  rintro ⟨a,p,q⟩ ⟨b,r,s⟩ h
  obtain ⟨hp,hq⟩ := pieces h
  have e := box_inj (array_inj small (boxes_fit small ⟨a,p⟩) (boxes_fit small ⟨b,r⟩) hp)
  have ab : a = b := congrArg Sigma.fst e
  subst b
  have pr : p = r := eq_of_heq (Sigma.mk.inj e).2
  have qs := array_inj small (boxes_fit small ⟨a,q⟩) (boxes_fit small ⟨a,s⟩) hq
  have eq : q = s := Contents.Tableau.ext (congrFun qs)
  subst r
  subst s
  rfl

def outputData (n : ℕ) : Output n Unit ↪ Bits (dataBits n) where
  toFun i := Fin.append (number n i.1.1.val) (tableaux n i.1.2)
  inj' := by
    rintro ⟨⟨d,p⟩,⟨⟩⟩ ⟨⟨e,q⟩,⟨⟩⟩ h
    obtain ⟨hs,he⟩ := pieces h
    have eq := Fin.ext (number_inj (Nat.le_of_lt_succ d.isLt) (Nat.le_of_lt_succ e.isLt) hs)
    subst e
    have pq : p = q := tableaux_injective (Nat.le_of_lt_succ d.isLt) he
    subst q
    rfl

variable (h : dataBits n ≤ q)

def start : EuclideanSpace ℂ (Input n Unit) →ₗᵢ[ℂ] State q :=
  Code.encode ((inputData n).trans (pad h))

def finish : EuclideanSpace ℂ (Output n Unit) →ₗᵢ[ℂ] State q :=
  Code.encode ((outputData n).trans (pad h))

theorem start_basis (i : Input n Unit) :
    start h (EuclideanSpace.basisFun _ ℂ i) =
      EuclideanSpace.basisFun _ ℂ (pad h (inputData n i)) :=
  Code.basis _ _

theorem finish_basis (i : Output n Unit) :
    finish h (EuclideanSpace.basisFun _ ℂ i) =
      EuclideanSpace.basisFun _ ℂ (pad h (outputData n i)) :=
  Code.basis _ _

/-- The index of the partial trace consists exactly of the suffix bits. -/
def split : State q →ₗᵢ[ℂ] WithWork (Bits (q-dataBits n)) (State (dataBits n)) where
  toFun x := WithLp.toLp 2 fun w => WithLp.toLp 2 fun b => x (joinBits h (w,b))
  map_add' _ _ := rfl
  map_smul' _ _ := rfl
  norm_map' x := by
    apply (sq_eq_sq₀ (norm_nonneg _) (norm_nonneg _)).mp
    rw [PiLp.norm_sq_eq_of_L2, EuclideanSpace.norm_sq_eq x,
      ← Equiv.sum_comp (joinBits h), Fintype.sum_prod_type]
    exact Finset.sum_congr rfl fun _ _ => EuclideanSpace.norm_sq_eq _

theorem split_apply (x : State q) (w : Bits (q-dataBits n)) (i : Bits (dataBits n)) :
    split h x w i = x (joinBits h (w,i)) := rfl

private theorem clean_apply {ι : Type} [Fintype ι] {b : ℕ} (v w : ι) (x : State b) :
    TraceChannel.clean v x w = if w = v then x else 0 := by
  change (PiLp.single (β := fun _ : ι => State b) 2 v x) w = _
  rw [PiLp.single_apply]

theorem split_pad_basis (b : Bits (dataBits n)) :
    split h (EuclideanSpace.basisFun _ ℂ (pad h b)) =
      TraceChannel.clean (blank (q-dataBits n)) (EuclideanSpace.basisFun _ ℂ b) := by
  ext w i
  rw [split_apply,clean_apply]
  have pb : pad h b = joinBits h (blank _,b) := rfl
  simp only [EuclideanSpace.basisFun_apply,PiLp.single_apply,pb,(joinBits h).injective.eq_iff,
    Prod.mk.injEq]
  by_cases hw : w = blank (q-dataBits n) <;>
    simp [PiLp.single_apply,hw]

theorem split_pad {A : Type} [Fintype A] (c : A ↪ Bits (dataBits n)) :
    (split h).comp (Code.encode (c.trans (pad h))) =
      (TraceChannel.clean (blank (q-dataBits n))).comp (Code.encode c) := by
  apply LinearIsometry.ext
  intro x
  rw [← (EuclideanSpace.basisFun A ℂ).sum_repr x]
  simp only [map_sum,map_smul]
  apply Finset.sum_congr rfl
  intro i _
  congr 1
  change split h (Code.encode _ _) = TraceChannel.clean _ (Code.encode c _)
  rw [Code.basis,Code.basis]
  exact split_pad_basis h _

theorem split_start :
    (split h).comp (start h) =
      (TraceChannel.clean (blank (q-dataBits n))).comp (Code.encode (inputData n)) :=
  split_pad h _

theorem split_finish :
    (split h).comp (finish h) =
      (TraceChannel.clean (blank (q-dataBits n))).comp (Code.encode (outputData n)) :=
  split_pad h _

end Fourier.Staircase
