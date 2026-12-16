import Fourier.FrameOrder

/-!
# Adjacent exchanges of named secondary bands

The lists here include empty bands. Each move stores the prefix
preceding the two participating bands so that its physical offset
can later be computed by summing the current lengths. The trace
judgment checks adjacency, including all intermediate lists.
-/

namespace Fourier.Secondary

structure Slot where
  side : Bool
  chunk : ℕ
  band : ℕ
  deriving DecidableEq

structure Move where
  pre : List Slot
  x : Slot
  y : Slot

def Move.shift (p : List Slot) (m : Move) : Move := ⟨p ++ m.pre,m.x,m.y⟩
def Move.flip (m : Move) : Move := ⟨m.pre,m.y,m.x⟩

inductive Trace : List Slot → List Move → List Slot → Prop
  | nil (xs : List Slot) : Trace xs [] xs
  | cons {p x y r ms z} (rest : Trace (p ++ y :: x :: r) ms z) :
      Trace (p ++ x :: y :: r) (⟨p,x,y⟩ :: ms) z

variable {xs ys zs : List Slot} {ms ns : List Move}

theorem Trace.single (p : List Slot) (x y : Slot) (r : List Slot) :
    Trace (p ++ x :: y :: r) [⟨p,x,y⟩] (p ++ y :: x :: r) :=
  cons (nil _)

theorem Trace.append (h : Trace xs ms ys) (k : Trace ys ns zs) :
    Trace xs (ms ++ ns) zs := by
  induction h with
  | nil => exact k
  | cons _ ih => exact cons (ih k)

theorem Trace.context (h : Trace xs ms ys) (l r : List Slot) :
    Trace (l ++ xs ++ r) (ms.map (Move.shift l)) (l ++ ys ++ r) := by
  induction h with
  | nil => exact nil _
  | @cons p x y s ms z rest ih =>
    simp only [List.map_cons,Move.shift,List.append_assoc,List.cons_append] at ih ⊢
    rw [← List.append_assoc l p]
    apply cons
    simpa only [List.append_assoc] using ih

theorem Trace.before (h : Trace xs ms ys) (l : List Slot) :
    Trace (l ++ xs) (ms.map (Move.shift l)) (l ++ ys) := by
  simpa using h.context l []

theorem Trace.after (h : Trace xs ms ys) (r : List Slot) :
    Trace (xs ++ r) ms (ys ++ r) := by
  have eq : Move.shift [] = id := by funext m; cases m; rfl
  simpa only [eq,List.map_id,List.nil_append] using h.context [] r

theorem Trace.back (h : Trace xs ms ys) :
    Trace ys (ms.reverse.map Move.flip) xs := by
  induction h with
  | nil => exact nil _
  | @cons p x y r ms z rest ih =>
    rw [List.reverse_cons,List.map_append]
    exact ih.append (single p y x r)

theorem Trace.perm (h : Trace xs ms ys) : xs.Perm ys := by
  induction h with
  | nil => exact .refl _
  | @cons p x y r ms z rest ih =>
    exact ((List.Perm.swap y x r).append_left p).trans ih

/-- Move one band to the right over a list, preserving its order. -/
def line (x : Slot) : List Slot → List Move
  | [] => []
  | y :: ys => ⟨[],x,y⟩ :: (line x ys).map (Move.shift [y])

theorem line_trace (x : Slot) (ys : List Slot) :
    Trace (x :: ys) (line x ys) (ys ++ [x]) := by
  induction ys with
  | nil => exact .nil _
  | cons y ys ih => exact Trace.cons (p := []) (x := x) (y := y) (r := ys) (ih.before [y])

/-- Exchange adjacent lists by crossing the last left band first. -/
def cross : List Slot → List Slot → List Move
  | [],_ => []
  | x :: xs,ys => (cross xs ys).map (Move.shift [x]) ++ line x ys

theorem cross_trace (xs ys : List Slot) :
    Trace (xs ++ ys) (cross xs ys) (ys ++ xs) := by
  induction xs with
  | nil => simp only [cross,List.nil_append,List.append_nil]; exact .nil _
  | cons x xs ih =>
    exact (ih.before [x]).append (by
      simpa only [List.append_assoc,List.cons_append,List.nil_append] using
        (line_trace x ys).after xs)

theorem line_count (x : Slot) (ys : List Slot) : (line x ys).length = ys.length := by
  induction ys <;> simp_all [line]

theorem cross_count (xs ys : List Slot) :
    (cross xs ys).length = xs.length * ys.length := by
  induction xs <;> simp_all [cross,line_count,Nat.succ_mul]

theorem line_mem {x : Slot} {m : Move} (h : m ∈ line x ys) : m.x = x ∧ m.y ∈ ys := by
  induction ys generalizing m with
  | nil => simp [line] at h
  | cons y ys ih =>
    rw [line,List.mem_cons] at h
    rcases h with rfl|h
    · exact ⟨rfl,List.mem_cons_self⟩
    · obtain ⟨m,hm,rfl⟩ := List.mem_map.mp h
      exact ⟨(ih hm).1,List.mem_cons_of_mem _ (ih hm).2⟩

theorem cross_mem {m : Move} (h : m ∈ cross xs ys) : m.x ∈ xs ∧ m.y ∈ ys := by
  induction xs generalizing m with
  | nil => simp [cross] at h
  | cons x xs ih =>
    rw [cross,List.mem_append] at h
    rcases h with h|h
    · obtain ⟨m,hm,rfl⟩ := List.mem_map.mp h
      exact ⟨List.mem_cons_of_mem _ (ih hm).1,(ih hm).2⟩
    · exact ⟨List.mem_cons.mpr (Or.inl (line_mem h).1),(line_mem h).2⟩

end Fourier.Secondary
