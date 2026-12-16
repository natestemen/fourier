import Fourier.SlicePlace

/-!
# Restoring exterior matching bits to an internal table

Every external hit subtracts one from the available capacity. The
equations count hits separately on both axes without a contiguity
assumption on the surviving positions.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice.Place
open Edge Geometry
variable {n r q : ℕ} {cs : List Cell} {c : Cell} (P : Place n r q)

def recover (d : Cell) : Cell := (d.1 - P.i,d.2 - P.j)

@[simp] theorem recover_cell (c : Cell) : P.recover (P.cell c) = c := by simp [recover,cell]

theorem recover_mem {d : Cell} (h : d ∈ cs.map P.cell) : P.recover d ∈ cs := by
  obtain ⟨e,he,rfl⟩ := List.mem_map.mp h
  rwa [recover_cell]

def sew (U : BitTable P.tail) (T : BitTable cs) : BitTable (P.table cs) :=
  fun z => if h : z.val ∈ cs.map P.cell then T ⟨P.recover z.val,P.recover_mem h⟩
    else U ⟨z.val,(List.mem_append.mp z.property).resolve_left h⟩

variable (U : BitTable P.tail)

theorem sew_cell (T : BitTable cs) (h : c ∈ cs) :
    P.sew U T ⟨P.cell c,List.mem_append_left _ (List.mem_map_of_mem h)⟩ = T ⟨c,h⟩ := by
  simp only [sew,dif_pos (List.mem_map_of_mem (f := P.cell) h)]
  exact congrArg T (Subtype.ext (P.recover_cell c))

theorem sew_tail (T : BitTable cs) (nd : (P.table cs).Nodup) {d : Cell} (h : d ∈ P.tail) :
    P.sew U T ⟨d,List.mem_append_right _ h⟩ = U ⟨d,h⟩ := by
  have ne : d ∉ cs.map P.cell := fun e => (List.nodup_append.mp nd).2.2 _ e _ h rfl
  simp [sew,ne]

theorem sew_injective : Function.Injective (P.sew (cs := cs) U) := by
  intro x y eq
  funext z
  rw [← P.sew_cell U x z.property,← P.sew_cell U y z.property,eq]

theorem sew_nil (T : BitTable []) : P.sew U T = U := by
  funext z
  simp [sew]

theorem sew_step (T : BitTable (c::cs)) (fr : c ∉ cs)
    (fresh : P.cell c ∉ P.table cs) :
    expose fresh (P.sew U T) = ((expose fr T).1,P.sew U (expose fr T).2) := by
  apply Prod.ext
  · exact P.sew_cell U T List.mem_cons_self
  · funext z
    have ne : z.val ≠ P.cell c := fun h => fresh (h ▸ z.property)
    change P.sew U T ⟨z.val,List.mem_cons_of_mem _ z.property⟩ = _
    simp only [sew,List.map_cons,List.mem_cons,ne,false_or,expose,Equiv.coe_fn_mk]

theorem fresh (nd : (P.table (c::cs)).Nodup) :
    P.cell c ∉ P.table cs ∧ c ∉ cs ∧ (P.table cs).Nodup := by
  obtain ⟨f,h⟩ := List.nodup_cons.mp nd
  exact ⟨f,fun w => f (List.mem_append_left _ (List.mem_map_of_mem w)),h⟩

theorem translated (T : BitTable cs) (nd : (P.table cs).Nodup) (e : Edge) :
    hits (P.sew U T) (P.edge e) = hits T e + hits U (P.edge e) := by
  induction cs with
  | nil => change hits (cs := P.tail) (P.sew U T) (P.edge e) = _
           simp only [P.sew_nil,show hits T e = 0 by cases e <;> simp [hits,pending],zero_add]
  | cons c cs ih =>
    obtain ⟨f,h,t⟩ := P.fresh nd
    have hh := ih (expose h T).2 t
    cases e with
    | row i =>
      refine (pending_step Prod.fst (P.i+i) f (P.sew U T)).trans ?_
      rw [P.sew_step U T h f]
      simp only [hits,edge] at hh ⊢
      rw [hh,pending_step _ _ h,Nat.add_assoc]
      simp [cell]
    | col i =>
      refine (pending_step Prod.snd (P.j+i) f (P.sew U T)).trans ?_
      rw [P.sew_step U T h f]
      simp only [hits,edge] at hh ⊢
      rw [hh,pending_step _ _ h,Nat.add_assoc]
      simp [cell]

theorem quiet (T : BitTable cs) (nd : (P.table cs).Nodup) (e : Edge)
    (away : ∀ d ∈ cs, e ≠ row (P.cell d).1 ∧ e ≠ col (P.cell d).2) :
    hits (P.sew U T) e = hits U e := by
  induction cs with
  | nil => rw [P.sew_nil];rfl
  | cons c cs ih =>
    obtain ⟨f,h,t⟩ := P.fresh nd
    obtain ⟨a,b⟩ := away c List.mem_cons_self
    refine (hits_quiet f (P.sew U T) e a b).trans ?_
    rw [P.sew_step U T h f]
    exact ih _ t (fun d hd => away d (List.mem_cons_of_mem _ hd))

end Fourier.RectangleSchedule.UnitGrid.Slice.Place
