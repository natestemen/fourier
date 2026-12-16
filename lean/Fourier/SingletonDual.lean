import Fourier.SingletonCellFlip
import Fourier.SingletonWaiting

/-!
# Reversing a singleton frontier

Reflection exchanges row and column names, reverses the chain of
diagrams, and transposes each pending bit. This is an equivalence on
actual physical labels for every table presentation.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip

variable {n i : ℕ} {a b : Frontier} {c : Cell} {cs ds : List Cell} {s : Orientation}

def opposite : Edge → Edge | row i => col i | col i => row i

@[simp] theorem opposite_opposite (e : Edge) : opposite (opposite e) = e := by cases e <;> rfl

def turn (a : Frontier) := a.reverse.map opposite

@[simp] theorem turn_length (a : Frontier) : (turn a).length = a.length := by simp [turn]

@[simp] theorem turn_append (a b : Frontier) : turn (a ++ b) = turn b ++ turn a := by
  simp [turn]

@[simp] theorem turn_turn (a : Frontier) : turn (turn a) = a := by
  simp [turn,List.map_reverse,Function.comp_def]

@[simp] theorem turn_initial (n : ℕ) : turn (initial n n) = initial n n := by
  simp [initial,rows,cols,turn,List.map_reverse,Function.comp_def,opposite]

def transposed (cs : List Cell) : List Cell := cs.map Prod.swap

@[simp] theorem mem_transposed : c ∈ transposed cs ↔ c.swap ∈ cs := by
  simp only [transposed,List.mem_map]
  exact ⟨by rintro ⟨t,ht,rfl⟩;exact ht,fun h => ⟨c.swap,h,rfl⟩⟩

@[simp] theorem transposed_transposed (cs : List Cell) : transposed (transposed cs) = cs := by
  simp [transposed,Function.comp_def]

theorem flip_vertex (av : Reachable n a (c::cs)) :
    vertex n c + vertex n c.swap = n+n := by
  obtain ⟨d,e,_⟩ := av
  obtain ⟨u,v⟩ := mem_cells.mp (e.mem_iff.mpr (List.mem_append_right d List.mem_cons_self))
  simp only [vertex,Prod.fst_swap,Prod.snd_swap]
  omega

theorem flip_adjacent (av : Reachable n a (c::cs)) (adj : Adjacent n c a b) :
    Adjacent n c.swap (turn a) (turn b) := by
  have ver := flip_vertex av
  have len := av.shuffle.2.2
  obtain ⟨l,r,hl,rfl,rfl⟩ := adj
  refine ⟨turn r,turn l,?_,?_,?_⟩
  · simp only [List.length_append,List.length_cons] at len
    rw [turn_length]
    omega
  · simp [turn,opposite]
  · simp [turn,opposite]

private theorem turn_rows (a : Frontier) :
    (turn a).filterMap rowName = (a.filterMap colName).reverse := by
  have h : (fun x => rowName (opposite x)) = colName := by funext e;cases e <;> rfl
  simp [turn,List.filterMap_map,h,List.filterMap_reverse]

private theorem turn_cols (a : Frontier) :
    (turn a).filterMap colName = (a.filterMap rowName).reverse := by
  have h : (fun x => colName (opposite x)) = rowName := by funext e;cases e <;> rfl
  simp [turn,List.filterMap_map,h,List.filterMap_reverse]

theorem turn_live : Live c (turn a) ↔ Live c.swap a := by
  induction a with
  | nil => simp [turn,Live]
  | cons e a ih =>
    rw [show turn (e::a) = turn a ++ [opposite e] by simp [turn],Live.append,ih]
    have hr : row c.1 ∈ turn a ↔ col c.1 ∈ a := by
      rw [turn,List.mem_map]
      constructor
      · rintro ⟨d,hd,he⟩
        have h := congrArg opposite he
        rw [opposite_opposite] at h
        change d = col c.1 at h
        exact h ▸ List.mem_reverse.mp hd
      · intro h; exact ⟨col c.1,List.mem_reverse.mpr h,rfl⟩
    cases e <;> simp [Live,hr,opposite,or_comm,and_comm,eq_comm]

theorem Reachable.turn (av : Reachable n a cs) :
    Reachable n (UnitGrid.turn a) (transposed cs) := by
  refine of_shuffle ⟨?_,?_,?_⟩ (av.distinct.map (fun _ _ h => congrArg Prod.swap h)) ?_
  · rw [turn_rows,av.shuffle.2.1]
  · rw [turn_cols,av.shuffle.1,List.reverse_reverse]
  · rw [turn_length,av.shuffle.2.2]
  · intro c; rw [mem_transposed,av.live,turn_live]


/-- The pending tables need not be listed in corresponding order. -/
structure Mirror (a : Frontier) (cs : List Cell) (b : Frontier) (ds : List Cell) : Prop where
  path : turn a = b
  table : ∀ c, c ∈ ds ↔ c.swap ∈ cs

namespace Mirror
variable (f : Mirror a cs b ds)

theorem canonical (a : Frontier) (cs : List Cell) : Mirror a cs (turn a) (transposed cs) :=
  ⟨rfl,fun _ => mem_transposed⟩

theorem start (n : ℕ) : Mirror (initial n n) (cells n n) (initial n n) (cells n n) :=
  ⟨turn_initial _,fun _ => by rw [mem_cells,mem_cells];exact and_comm⟩

theorem symm (f : Mirror a cs b ds) : Mirror b ds a cs :=
  ⟨by rw [← f.path,turn_turn],fun c => (f.table c.swap).symm⟩

theorem length (f : Mirror a cs b ds) : a.length = b.length := by rw [← f.path,turn_length]

def tableFlip (f : Mirror a cs b ds) (T : BitTable cs) : BitTable ds :=
  fun c => T ⟨c.val.swap,(f.table _).mp c.property⟩

theorem booked_flip (T : BitTable cs) (c : Cell) :
    booked (f.tableFlip T) c = booked T c.swap := by
  by_cases h : c ∈ ds
  · rw [booked,booked,dif_pos h,dif_pos ((f.table _).mp h)]
    rfl
  · simp [booked,h,mt (f.table _).mpr h]

theorem pending_flip (T : BitTable cs) (u : Cell → ℕ) (i : ℕ) :
    pending u i (f.tableFlip T) = pending (u ∘ Prod.swap) i T := by
  unfold pending
  refine Finset.sum_bij (fun c _ => c.swap) ?_ ?_ ?_ ?_
  · intro c h;exact List.mem_toFinset.mpr ((f.table _).mp (List.mem_toFinset.mp h))
  · intro x _ y _ he;exact congrArg Prod.swap he
  · intro c h;exact ⟨c.swap,List.mem_toFinset.mpr ((f.table _).mpr (List.mem_toFinset.mp h)),rfl⟩
  · intro c h
    rw [dif_pos (List.mem_toFinset.mp h),dif_pos ((f.table _).mp (List.mem_toFinset.mp h))]
    rfl

theorem link {T : BitTable cs} {e : Edge} {X Y : YoungDiagram}
    (z : (grid s).Link T e X Y) : (grid s).Link (f.tableFlip T) (opposite e) Y X := by
  cases e with
  | row i =>
    obtain ⟨v,h⟩ := z
    change X.card + pending Prod.fst i T = Y.card+1 at h
    refine ⟨small_valid _ v.le (by omega),?_⟩
    change X.card + pending Prod.snd i (f.tableFlip T) = Y.card+1
    rw [f.pending_flip]; exact h
  | col i =>
    obtain ⟨v,h⟩ := z
    change Y.card + pending Prod.snd i T = X.card+1 at h
    refine ⟨small_valid _ v.le (by omega),?_⟩
    change Y.card + pending Prod.fst i (f.tableFlip T) = X.card+1
    rw [f.pending_flip]; exact h

def label (f : Mirror a cs b ds) (x : (grid s).Cut a cs) : (grid s).Cut b ds where
  bits := f.tableFlip x.bits
  shape i := x.shape (a.length-i)
  start := x.finish _ (by omega)
  finish i hi := by rw [Nat.sub_eq_zero_of_le (f.length.le.trans hi)];exact x.start
  link i e he := by
    have hi : i < a.length := by
      rw [f.length]
      exact (List.getElem?_eq_some_iff.mp he).choose
    rw [← f.path,turn,List.getElem?_map,List.getElem?_reverse hi] at he
    obtain ⟨d,hd,rfl⟩ := Option.map_eq_some_iff.mp he
    have h := f.link (x.link _ d hd)
    rw [show a.length-1-i+1 = a.length-i by omega,show a.length-1-i = a.length-(i+1) by omega] at h
    exact h

theorem twice (x : (grid s).Cut a cs) : f.symm.label (f.label x) = x := by
  refine Cut.ext ?_ ?_
  · rfl
  funext i
  change x.shape (a.length-(b.length-i)) = x.shape i
  rw [← f.length]
  by_cases hi : i ≤ a.length
  · rw [Nat.sub_sub_self hi]
  · rw [x.finish _ (by omega),x.finish _ (by omega)]

def labels (f : Mirror a cs b ds) (s : Orientation) : (grid s).Cut a cs ≃ (grid s).Cut b ds where
  toFun := f.label
  invFun := f.symm.label
  left_inv := f.twice
  right_inv := f.symm.twice

theorem shape (x : (grid s).Cut a cs) (i : ℕ) :
    (f.labels s x).shape i = x.shape (a.length-i) := rfl

theorem booked (x : (grid s).Cut a cs) (c : Cell) :
    Geometry.booked (f.labels s x).bits c = Geometry.booked x.bits c.swap :=
  f.booked_flip x.bits c

end Mirror
end Fourier.RectangleSchedule.UnitGrid
