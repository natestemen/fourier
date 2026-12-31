import Fourier.StaircaseFourierIndex

/-!
# The save operation on a particular oriented band

The letter count depends on the coherent size. The old file is a
spectator during this extraction. On its support the selected memory
slot is blank, so moving the new index into that slot is reversible.
-/
noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Transform.Index.Save
open Contents Contents.Reading Carrier.Circuit Young Strip
open RectangleSchedule RectangleSchedule.UnitGrid RectangleSchedule.Geometry Cut.Axes
open CliffordT

variable {b m : ℕ} {R : Type} [Fintype R]

def stage (d : Bands.Bank.Directions (Key b)) (js : List (Key b))
    (x : Source b R) (z : Tag b R) :=
  Bands.Bank.saveAll (b/M) (incoming z.1.val b) d js (Chunks.sector x z.1 z.2.1) z.2.2

theorem stage_ip (d : Bands.Bank.Directions (Key b)) (js : List (Key b)) (nd : js.Nodup)
    (x y : Source b R) : (∑ z : Tag b R, ip (stage d js x z) (stage d js y z)) = inner ℂ x y := by
  rw [Fintype.sum_sigma,PiLp.inner_apply,Fintype.sum_prod_type,Fintype.sum_sigma]
  refine Finset.sum_congr rfl fun a _ => ?_
  rw [Fintype.sum_prod_type,Finset.sum_comm (s := Finset.univ (α := GroupN a.val))]
  refine Finset.sum_congr rfl fun u _ => ?_
  apply (prefix_ip d js nd (Chunks.sector x a u) (Chunks.sector y a u)).trans
  refine Finset.sum_congr rfl fun g _ => ?_
  rw [RCLike.inner_apply,mul_comm];rfl

def family (R : Type) (d : Bands.Bank.Directions (Key b)) (j : Key b) :
    Family (Tag b R) (b/M) where
  size z := count z.1.val j
  fits _ := min_le_left _ _
  X z := GroupN z.1.val
  W z := Memory (count z.1.val j)
  finiteX _ := inferInstance
  finiteW _ := inferInstance
  action z := incoming z.1.val b j
  law _ := Cut.Axes.law j
  unit _ := incoming_ip j
  swap _ := Carrier.save (Bands.seeds (b/M) (d j))

variable (ref : Logical m →ₗᵢ[ℂ] Source b R)
    (d : Bands.Bank.Directions (Key b)) (js : List (Key b)) (nd : js.Nodup) (j : Key b)

def wave (nd : js.Nodup) (j : Key b) : (family R d j).Wave m where
  coeff x z := put none (stage d js (ref x) z)
  inner_eq x y := by
    refine Eq.trans ?_ ((stage_ip d js nd (ref x) (ref y)).trans (ref.inner_map_map x y))
    exact Finset.sum_congr rfl fun z _ => put_ip none _ _

def reset {I : Type} {a : I → ℕ} (f : Bank.MemoryFile a) (i : I) :=
  Function.update f i none

def clear (j : Key b) (z : Tag b R) : Tag b R :=
  ⟨z.1,z.2.1,reset z.2.2 j⟩

theorem value (x : Logical m) (z : Tag b R) :
    (wave ref d js nd j).changed.coeff x z =
      saved (incoming z.1.val b j) (Bands.seeds (b/M) (d j)) (stage d js (ref x) z) := rfl

theorem transferred (x : Logical m) (z : Tag b R) :
    (wave ref d js nd j).changed.coeff x (clear j z) (z.2.2 j) =
      stage d (j::js) (ref x) z := by
  rw [value,stage,stage,Bands.Bank.saveAll]
  rfl

private theorem unused {I X : Type} {a : I → ℕ} (w : ℕ) (A : Bank.Family a X)
    (e : Bands.Bank.Directions I) (is : List I) (v : X → ℂ) {i : I}
    (fresh : i ∉ is) (f : Bank.MemoryFile a) (h : f i ≠ none) :
    Bands.Bank.saveAll w A e is v f = 0 := by
  induction is generalizing f with
  | nil => exact if_neg (show f ≠ Bank.blank a from fun eq => h (congrFun eq i))
  | cons j js ih =>
    obtain ⟨ne,absent⟩ := not_or.mp (mt List.mem_cons.mpr fresh)
    simp only [Bands.Bank.saveAll]
    rw [ih absent (Function.update f j none) (by rwa [Function.update_of_ne ne]),map_zero]
    rfl

theorem no_copy (x : Logical m) (z : Tag b R) (absent : j ∉ js) (busy : z.2.2 j ≠ none) :
    (wave ref d js nd j).changed.coeff x z = 0 := by
  rw [value,stage,unused _ _ d js _ absent _ busy,map_zero]
  rfl

/-- Reversibly exchange the extracted index with its destination. -/
def moveSlot {I : Type} {a : I → ℕ} (i : I) :
    Equiv.Perm (Bank.MemoryFile a × Memory (a i)) := by
  let f : Bank.MemoryFile a × Memory (a i) → Bank.MemoryFile a × Memory (a i) :=
    fun x => (Function.update x.1 i x.2,x.1 i)
  have undo : Function.Involutive f := by
    rintro ⟨v,y⟩
    simp [f,Function.update_idem]
  exact ⟨f,f,undo,undo⟩

theorem moved (x : Logical m) (z : Tag b R) (absent : j ∉ js)
    (a : Memory (count z.1.val j)) :
    let y := moveSlot (a := count z.1.val (b := b)) j (z.2.2,a)
    (wave ref d js nd j).changed.coeff x ⟨z.1,z.2.1,y.1⟩ y.2 =
      put none (stage d (j::js) (ref x) z) a := by
  intro y
  by_cases h : a = none
  · subst a
    rw [put,if_pos rfl]
    exact transferred ref d js nd j x z
  · rw [put,if_neg h]
    refine congrFun (no_copy ref d js nd j x ⟨z.1,z.2.1,y.1⟩ absent ?_) y.2
    change y.1 j ≠ none
    have get {I : Type} {k : I → ℕ} (f : Bank.MemoryFile k) (i : I) (v : Memory (k i)) :
        (moveSlot i (f,v)).1 i = v := by simp [moveSlot]
    exact fun eq => h ((get z.2.2 j a).symm.trans eq)

theorem finished (late : Bool) (x : Source b R) (z : Tag b R) :
    stage (reading late) (ids b) x z = savedAt late x z := rfl

end Fourier.Staircase.Transform.Index.Save
