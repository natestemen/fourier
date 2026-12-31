import Fourier.StaircaseExchangeBankDecode

/-!
# The padded embedding and the processor invocation at one slot

The label storage is a single public file. It is the same size
before and after the walk, including when only a subset of the
sectors is active.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.UnitGrid.Chunks CliffordT Exterior.Batch

variable {ι : Type} [Fintype ι] {U V : ι → Frame}
    {c m q n t N p r k : ℕ} {D : Processor m N p r n} {a b : Frontier}
    {B : ι → Banks c} {s : Array.Slot} {xs : List Array.Slot}

abbrev Tracks (B : ι → Banks c) (m q : ℕ) (a : Frontier) (xs : List Array.Slot)
    (U : ι → Frame) := ∀ i, Track (B i) q m a xs (U i)

def layout (n : ℕ) (h : ι ↪ Bits t) (y : Tracks B m q a xs U) :
    Layout U (n+(t+file m c q)) :=
  let e := together (J := fun i => (U i).Key) (f := fun i => record (B i) q m a xs) h
    (fun i => (y i).record_inj)
  ⟨fun i => Fin.append (fun _ : Fin n => false) (e i),
    fun _ _ eq => e.injective (Binary.pieces eq).2⟩

abbrev At (B : ι → Banks c) (s : Array.Slot) (a b : Frontier) (T : Row m U V) :=
  ∀ i, Here (B i) s a b (T i)

variable {L : Alphabet D} (h : ι ↪ Bits t) (y : Tracks B m q a (s::xs) U)
    {T : Row m U V} (pos : At B s a b T) {F G : Circuit (n+(t+file m c q))}

def continueAt : Tracks B m q b xs V := fun i => (y i).advance (pos i)

def names : T.Sector ↪ Bits (t+file m c q) :=
  together (J := fun i => (T i).Sector) (f := fun i => tag (B i) q a s xs (T i))
    h (fun i => tag_inj (y i) (pos i))

def adapters (test : ∀ i, read L (B i) q s xs a b (h i) F G (T i)) :
    (D.build T).Adapters (layout n h y) (layout n h (continueAt y pos)) where
  tag := names h y pos
  before := F
  after := G
  enter x := by
    have e : eval F (code (layout n h y) x) =
        Hardware.pack (names h y pos) ((D.build T).input x) := by
      rw [code_sum,Hardware.pack,Fintype.sum_sigma]
      simp only [map_sum,map_smul]
      exact Finset.sum_congr rfl fun i _ => collect (y i) (pos i) (test i) (x i)
    rw [e,dist_self]
    exact mul_nonneg (tol_nonneg _) (norm_nonneg _)
  leave x := by
    have e : eval G (code (layout n h (continueAt y pos)) x) =
        Hardware.pack (names h y pos) ((D.build T).output x) := by
      rw [code_sum,Hardware.pack,Fintype.sum_sigma]
      simp only [map_sum,map_smul]
      exact Finset.sum_congr rfl fun i _ => release (pos i) (test i) (x i)
    rw [e,dist_self]
    exact mul_nonneg (tol_nonneg _) (norm_nonneg _)

theorem slot (test : ∀ i, read L (B i) q s xs a b (h i) F G (T i))
    (cost : F.length+G.length ≤ k) :
    fitted ι D (t+file m c q) k T (layout n h y) (layout n h (continueAt y pos))
      (Hardware.framed _ D.word F G) :=
  ⟨adapters h y pos test,rfl,cost⟩

end Fourier.Staircase.Exchange.OpenRun.Padding
