import Fourier.GridSlabs

/-!
# Consecutive run ranges from saved shapes

The two axes have exactly the same public number of bands. Their cuts
are independent and may coincide, including after the end of the active
word. List entries retain their original chunk and dyadic band numbers.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Contents Contents.Reading Contents.Reading.Bank Layout Carrier.Circuit
variable {n b : ℕ} {α : Type}

structure Span (α : Type) where
  name : α
  lo : ℕ
  hi : ℕ

inductive Tiles : ℕ → ℕ → List (Span α) → Prop
  | nil (j : ℕ) : Tiles j j []
  | cons {j k l} {x : Span α} {xs : List (Span α)} (start : x.lo = j)
      (stop : x.hi = k) (le : j ≤ k) (tail : Tiles k l xs) : Tiles j l (x::xs)

namespace Tiles

variable {i j l : ℕ} {xs ys : List (Span α)}

theorem le (h : Tiles i j xs) : i ≤ j := by
  induction h <;> omega

theorem append (h : Tiles i j xs) (g : Tiles j l ys) : Tiles i l (xs ++ ys) := by
  induction h with
  | nil => exact g
  | cons a b c _ ih => exact .cons a b c (ih g)

theorem flatten {N : ℕ} (f : ℕ → ℕ) (g : Fin N → List (Span α))
    (h : ∀ k, Tiles (f k.val) (f (k.val+1)) (g k)) :
    Tiles (f 0) (f N) ((List.finRange N).flatMap g) := by
  induction N generalizing f with
  | zero => exact .nil _
  | succ n ih =>
    rw [List.finRange_succ,List.flatMap_cons,List.flatMap_map]
    exact (h 0).append (ih (fun j => f (j+1)) _ (fun k => h k.succ))

end Tiles

abbrev Address (b : ℕ) := Fin (chunks b) × Fin (t b)
abbrev Record (n b : ℕ) := MemoryFile (amount (b := b) n)

def boundary (m : Record n b) (c : Bool) (i : Fin (chunks b)) (j : ℕ) :=
  startAt n b i + match m (c,i) with
  | none => if j = 0 then 0 else size n b i
  | some a => position a.1 b j 0

theorem boundary_zero (m : Record n b) (c : Bool) (i : Fin (chunks b)) :
    boundary m c i 0 = startAt n b i := by
  unfold boundary
  cases m (c,i) <;> simp [position_start,first,Contents.Reading.offset]

theorem boundary_last (sch : Schedule b) (m : Record n b) (c : Bool) (i : Fin (chunks b)) :
    boundary m c i (t b) = startAt n b (i+1) := by
  rw [← consecutive,boundary]
  cases m (c,i) with
  | none => simp [show t b ≠ 0 by unfold t; omega]
  | some a => exact congrArg (startAt n b i + ·) (position_full a.1 sch (fit n (c,i)))

theorem boundary_mono (sch : Schedule b) (m : Record n b) (c : Bool) (i : Fin (chunks b)) :
    Monotone (boundary m c i) := by
  intro j l h
  unfold boundary
  apply Nat.add_le_add_left
  cases m (c,i) with
  | none => dsimp; split_ifs <;> omega
  | some a => exact Slots.position_order a.1 sch (fit n (c,i)) h

def bands (m : Record n b) (c : Bool) (i : Fin (chunks b)) :=
  (List.finRange (t b)).flatMap fun j : Fin (t b) =>
    [Span.mk (i,j) (boundary m c i j) (boundary m c i (j.val+1))]

def partitions (m : Record n b) (c : Bool) :=
  (List.finRange (chunks b)).flatMap (bands m c)

theorem band_tiles (sch : Schedule b) (m : Record n b) (c : Bool) (i : Fin (chunks b)) :
    Tiles (startAt n b i) (startAt n b (i+1)) (bands m c i) := by
  rw [← boundary_zero m c i,← boundary_last sch m c i]
  unfold bands
  apply Tiles.flatten (boundary m c i)
  intro j
  exact .cons rfl rfl (boundary_mono sch m c i (Nat.le_succ j)) (.nil _)

theorem covers (sch : Schedule b) (small : n ≤ b) (m : Record n b) (c : Bool) :
    Tiles 0 n (partitions m c) := by
  have h := Tiles.flatten (startAt n b) (bands m c) (band_tiles sch m c)
  rw [last sch small,show startAt n b 0 = 0 by simp [startAt]] at h
  exact h

def addresses (b : ℕ) : List (Address b) :=
  (List.finRange (chunks b)).flatMap fun i => (List.finRange (t b)).map fun j => (i,j)

theorem names (m : Record n b) (c : Bool) :
    (partitions m c).map Span.name = addresses b := by
  simp only [partitions,addresses,bands,List.map_flatMap,List.map_singleton]
  apply congrArg (fun f => (List.finRange (chunks b)).flatMap f)
  funext i
  exact List.flatMap_pure_eq_map (fun j => (i,j)) _

theorem partition_length (m : Record n b) (c : Bool) :
    (partitions m c).length = chunks b * t b := by
  rw [← List.length_map (f := Span.name),names]
  simp [addresses,List.length_flatMap]

theorem endpoints (m : Record n b) (c : Bool) (x : Span (Address b))
    (mem : x ∈ partitions m c) :
    x.lo = boundary m c x.name.1 x.name.2 ∧
    x.hi = boundary m c x.name.1 (x.name.2+1) := by
  obtain ⟨i,_,h⟩ := List.mem_flatMap.mp mem
  obtain ⟨j,_,e⟩ := List.mem_flatMap.mp h
  simp only [List.mem_singleton] at e
  subst x
  exact ⟨rfl,rfl⟩

theorem slab_inside (sch : Schedule b) (m : Record n b) (c : Bool)
    (x : Span (Address b)) (mem : x ∈ partitions m c)
    (a : Index (amount n (c,x.name.1))) (hm : m (c,x.name.1) = some a)
    (r : Fin (count b)) :
    let V := (interval n (c,x.name.1)).localSlot a.1 sch (fit _ _) (x.name.2,r)
    x.lo ≤ V.offset ∧ V.offset + volume a.1 b x.name.2 r ≤ x.hi := by
  obtain ⟨lo,hi⟩ := endpoints m c x mem
  simp only [boundary,hm] at lo hi
  rw [← position_end a.1 sch (fit n (c,x.name.1)) x.name.2] at hi
  change x.lo ≤ startAt n b x.name.1 + position a.1 b x.name.2 r ∧
    startAt n b x.name.1 + position a.1 b x.name.2 r + volume a.1 b x.name.2 r ≤ x.hi
  rw [Nat.add_assoc,position_next,lo,hi]
  exact ⟨Nat.add_le_add_left (pos_mono a.1 _ (Nat.zero_le _)) _,
    Nat.add_le_add_left (pos_mono a.1 _ r.isLt) _⟩

end Fourier.RectangleSchedule.UnitGrid.Chunks
