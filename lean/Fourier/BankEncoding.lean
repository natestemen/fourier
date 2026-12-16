import Fourier.CutEncoding

/-!
# Chunk memory in binary

Store a presence bit and a padded list of boxes for each chunk.
The list determines the shape as well as the tableau. A presence
bit distinguishes a saved empty tableau from an unused slot.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
open Layout CliffordT Contents Carrier.Circuit
variable {n d b k : ℕ}

def boxes (a : Index d) : Fin d → Contents.Cell := a.2.box

theorem box_inj : Function.Injective (boxes (d := d)) := by
  rintro ⟨A,T⟩ ⟨B,U⟩ h
  change T.box = U.box at h
  have eq : A = B := by
    apply Subtype.ext
    apply YoungDiagram.ext
    apply Finset.ext
    intro p
    change p ∈ A.val ↔ p ∈ B.val
    rw [T.mem_iff,U.mem_iff,h]
  subst B
  exact congrArg (Sigma.mk A) (Tableau.ext (congrFun h))

theorem boxes_fit (small : d ≤ n) (a : Index d) (i : Fin d) : Fits n (boxes a i) := by
  have h := Shape.cell_bounds a.1 (i := (boxes a i).1) (j := (boxes a i).2)
    (a.2.val i).property
  exact ⟨h.1.le.trans small,h.2.le.trans small⟩

def memory (n k : ℕ) : Memory d → Bits (width n k + 1)
  | none => Fin.cons false (fun _ => false)
  | some a => Fin.cons true (array n k (boxes a))

theorem memory_inj (small : d ≤ n) (kd : d ≤ k) :
    Function.Injective (memory (d := d) n k) := by
  rintro (_|a) (_|b) e
  · rfl
  · simpa [memory] using congrFun e 0
  · simpa [memory] using congrFun e 0
  · refine congrArg some (box_inj (array_inj kd (boxes_fit small a) (boxes_fit small b) ?_))
    funext i
    simpa [memory] using congrFun e i.succ

def address (b : ℕ) : Key b ≃ Fin (2*chunks b) :=
  (Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans finProdFinEquiv

def bankBits (n b : ℕ) := 2*chunks b*(width n (w b)+1)

def bank (n : ℕ) (m : Record d b) : Bits (bankBits n b) :=
  fields fun i : Fin (2*chunks b) => memory n (w b) (m ((address b).symm i))

theorem bank_inj (small : d ≤ n) : Function.Injective (bank (d := d) (b := b) n) := by
  intro x y he
  funext i
  have fitd : amount d i ≤ d :=
    (min_le_right _ _).trans (Nat.sub_le _ _)
  apply memory_inj (fitd.trans small) (fit d i)
  obtain ⟨j,rfl⟩ := (address b).symm.surjective i
  exact congrFun (fields_inj he) j

theorem bank_bound (n : ℕ) (sch : Schedule b) : bankBits n b ≤ 12*b*sizeBits n := by
  have hk : 1 ≤ sizeBits n := by unfold sizeBits; omega
  have h : chunks b*w b ≤ 2*b :=
    (Nat.mul_le_mul_right _ sch.chunk_count).trans (by
      rw [Nat.mul_assoc, Nat.mul_comm M]
      exact Nat.mul_le_mul_left 2 sch.chunk)
  have t : width n (w b)+1 ≤ 3*(w b*sizeBits n) := by
    have h1 := Nat.mul_le_mul sch.w_pos hk
    unfold width
    nlinarith
  calc
    _ ≤ 2*chunks b * (3*(w b*sizeBits n)) := Nat.mul_le_mul_left _ t
    _ = 6*(chunks b*w b)*sizeBits n := by ring
    _ ≤ 6*(2*b)*sizeBits n := Nat.mul_le_mul_right _ (Nat.mul_le_mul_left _ h)
    _ = _ := by ring

end Fourier.RectangleSchedule.UnitGrid.Chunks.Binary
