import Fourier.OpenEncoder
import Fourier.SliceFrame

/-!
# Embedding a small cut into the full grid

A fixed exterior assignment determines zero or one available slot on
each edge. At every reachable local cut, sewing back the exterior
table and the two unchanged paths is an injection of legal labels.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice.Place
open Edge Geometry Strip
variable {n r q i : ℕ} {a : Frontier} {cs : List Cell} {e : Edge}
    {s : Orientation} (P : Place n r q) (Y : P.Exit s)

theorem local_link (nd : (P.table cs).Nodup) {X Z : YoungDiagram}
    (he : e ∈ finalPath r q) (T : BitTable cs) (h : (P.active Y).Link T e X Z) :
    (grid s).Link (P.sew Y.bits T) (P.edge e) X Z := by
  have fit := P.available Y he
  have eq := P.translated Y.bits T nd e
  cases e <;> obtain ⟨ok,d⟩ := h <;> refine ⟨ok,?_⟩ <;>
    simp only [active,grid,edge] at fit eq d ⊢ <;> omega

theorem outside_link (v : P.Valid) (av : Ready r q a cs) (T : BitTable cs)
    (h : (P.frame a)[i]? = some e) (out : i < P.pre.length ∨ P.pre.length+a.length ≤ i) :
    (grid s).Link (P.sew Y.bits T) e (Y.shape i) (Y.shape (i+1)) := by
  obtain ⟨t,u⟩ := P.exterior (av.shuffle.2.2.trans (end_length r q).symm) h out
  have eq := P.quiet Y.bits T (P.distinct v av).2 e (P.outside v av u)
  have w := Y.link i e t
  cases e <;> simp only [Link,eq] <;> exact w

variable (v : P.Valid) (av : Ready r q a cs)

def put (v : P.Valid) (av : Ready r q a cs) (x : (P.active Y).Cut a cs) :
    (grid s).Cut (P.frame a) (P.table cs) := by
  have len := av.shuffle.2.2
  refine ⟨P.sew Y.bits x.bits,P.stitch Y x,?_,?_,?_⟩
  · rw [P.outer Y x len (Or.inl (Nat.zero_le _)),Y.start]
  · intro i hi
    rw [P.length,len] at hi
    rw [P.outer Y x len (Or.inr (by omega)),Y.finish]
    rw [P.length,end_length]
    omega
  · intro i e he
    by_cases h : i < P.pre.length ∨ P.pre.length+a.length ≤ i
    · rw [P.outer Y x len (by omega),P.outer Y x len (by omega)]
      exact P.outside_link Y v av _ he h
    obtain ⟨d,hd,rfl⟩ := P.middle he (by omega) (by omega)
    have w := P.local_link Y (P.distinct v av).2 (occurs av hd) x.bits (x.link _ _ hd)
    rw [show i = P.pre.length+(i-P.pre.length) by omega,Nat.add_assoc,
      P.inner Y x (by omega),P.inner Y x (by omega)]
    exact w

theorem value (x : (P.active Y).Cut a cs) (hi : i ≤ r+q) :
    (P.put Y v av x).shape (P.pre.length+i) = x.shape i := P.inner Y x hi

theorem put_injective : Function.Injective (P.put Y v av) := by
  intro x y eq
  apply Cut.ext (P.sew_injective _ (congrArg Cut.bits eq))
  funext i
  by_cases hi : i ≤ r+q
  · rw [← P.value Y v av x hi,eq,P.value Y v av y hi]
  · have len := av.shuffle.2.2
    rw [x.finish _ (by omega),y.finish _ (by omega)]

def innerEnd : (P.active Y).OpenOutput r q := by
  refine ⟨fun _ => false,fun i => Y.shape (P.pre.length+min i (r+q)),?_,?_,?_⟩
  · simp [active]
  · intro i hi
    rw [end_length] at hi
    dsimp only
    rw [min_eq_right hi]
    rfl
  · intro i e he
    have hi := (List.getElem?_eq_some_iff.mp he).choose
    rw [end_length] at hi
    dsimp only
    rw [min_eq_left hi.le,min_eq_left hi,← Nat.add_assoc]
    have le := P.available Y (List.mem_of_getElem? he)
    have h := Y.link _ _ (P.at_edge he)
    have z : hits (cs := []) (fun _ => false) e = 0 := by cases e <;> simp [hits,pending]
    cases e <;> obtain ⟨w,d⟩ := h <;> refine ⟨w,?_⟩ <;>
      simp only [grid,active,edge] at le d ⊢ <;> omega

theorem end_ready (r q : ℕ) : Ready r q (finalPath r q) [] :=
  ⟨cells r q,by simp,traverse r q⟩

theorem fill_end :
    P.put Y v (end_ready r q) (P.innerEnd Y) = Y := by
  refine Cut.ext ?_ ?_
  · exact P.sew_nil Y.bits (P.innerEnd Y).bits
  funext i
  by_cases hi : P.pre.length ≤ i ∧ i ≤ P.pre.length + (r+q)
  · let j := i - P.pre.length
    have eq : i = P.pre.length + j := by unfold j;omega
    have le : j ≤ r+q := by unfold j;omega
    rw [eq,P.value Y v _ _ le]
    change Y.shape (P.pre.length + min j (r+q)) = _
    rw [min_eq_left le]
  · exact P.outer Y _ (end_length r q) (by omega)

end Fourier.RectangleSchedule.UnitGrid.Slice.Place
