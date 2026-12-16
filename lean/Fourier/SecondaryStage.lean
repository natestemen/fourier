import Fourier.SecondaryMoves

/-!
# Orientation stages

A stage has a single choice of orientation per band throughout its
entire trace. The lower band index is horizontal. On a tie the
horizontal band belongs to the original left panel. The adjoint
uses exactly the same orientations in the reverse order.
-/

namespace Fourier.Secondary

def Earlier (x y : Slot) :=
  x.band < y.band ∨ (x.band = y.band ∧ x.side = false ∧ y.side = true)

structure Stage where
  vertical : Slot → Bool
  moves : List Move

def Stage.Mixed (s : Stage) :=
  ∀ m ∈ s.moves,
    (s.vertical m.x = false ∧ s.vertical m.y = true ∧ Earlier m.x m.y) ∨
    (s.vertical m.y = false ∧ s.vertical m.x = true ∧ Earlier m.y m.x)

def Stage.shift (l : List Slot) (s : Stage) : Stage := ⟨s.vertical,s.moves.map (Move.shift l)⟩

def Stage.adj (s : Stage) : Stage := ⟨s.vertical,s.moves.reverse.map Move.flip⟩

def moves (ss : List Stage) := ss.flatMap Stage.moves

def shift (l : List Slot) (ss : List Stage) := ss.map (Stage.shift l)

def adj (ss : List Stage) := ss.reverse.map Stage.adj

variable {xs ys zs : List Slot} {ss tt : List Stage}

@[simp] theorem moves_append (ss tt : List Stage) :
    moves (ss ++ tt) = moves ss ++ moves tt := List.flatMap_append

@[simp] theorem moves_single (s : Stage) : moves [s] = s.moves := by simp [moves]

@[simp] theorem moves_shift (l : List Slot) (ss : List Stage) :
    moves (shift l ss) = (moves ss).map (Move.shift l) := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    simp only [shift,List.map_cons,moves,List.flatMap_cons,List.map_append,Stage.shift] at ih ⊢
    rw [ih]

@[simp] theorem moves_adj (ss : List Stage) :
    moves (adj ss) = (moves ss).reverse.map Move.flip := by
  induction ss with
  | nil => rfl
  | cons s ss ih =>
    rw [show adj (s :: ss) = adj ss ++ [s.adj] by simp [adj],
      moves_append,moves_single,ih]
    simp only [moves,List.flatMap_cons,List.reverse_append,List.map_append,Stage.adj]

@[simp] theorem length_shift (l : List Slot) (ss : List Stage) :
    (shift l ss).length = ss.length := List.length_map _

@[simp] theorem length_adj (ss : List Stage) : (adj ss).length = ss.length := by simp [adj]

structure Sweep (xs : List Slot) (ss : List Stage) (ys : List Slot) : Prop where
  trace : Trace xs (moves ss) ys
  mixed : ∀ s ∈ ss, s.Mixed

theorem Sweep.nil (xs : List Slot) : Sweep xs [] xs :=
  ⟨.nil _,by simp⟩

theorem Sweep.single (s : Stage) (t : Trace xs s.moves ys) (h : s.Mixed) :
    Sweep xs [s] ys := ⟨by rwa [moves_single],by simpa⟩

theorem Sweep.append (h : Sweep xs ss ys) (k : Sweep ys tt zs) :
    Sweep xs (ss ++ tt) zs := by
  refine ⟨by rw [moves_append];exact h.trace.append k.trace,fun s hs => ?_⟩
  exact (List.mem_append.mp hs).elim (h.mixed s) (k.mixed s)

theorem Sweep.before (h : Sweep xs ss ys) (l : List Slot) :
    Sweep (l ++ xs) (shift l ss) (l ++ ys) := by
  refine ⟨by rw [moves_shift];exact h.trace.before l,fun s hs m hm => ?_⟩
  obtain ⟨s,hs₁,rfl⟩ := List.mem_map.mp hs
  obtain ⟨m,hm₁,rfl⟩ := List.mem_map.mp hm
  exact h.mixed s hs₁ m hm₁

theorem Sweep.after (h : Sweep xs ss ys) (r : List Slot) :
    Sweep (xs ++ r) ss (ys ++ r) := ⟨h.trace.after r,h.mixed⟩

theorem Sweep.back (h : Sweep xs ss ys) : Sweep ys (adj ss) xs := by
  refine ⟨by rw [moves_adj];exact h.trace.back,fun s hs m hm => ?_⟩
  obtain ⟨s,hs₁,rfl⟩ := List.mem_map.mp hs
  obtain ⟨m,hm₁,rfl⟩ := List.mem_map.mp hm
  exact (h.mixed s (List.mem_reverse.mp hs₁) m (List.mem_reverse.mp hm₁)).symm

end Fourier.Secondary
