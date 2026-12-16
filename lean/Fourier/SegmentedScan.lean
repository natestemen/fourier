import Fourier.FmmIntegerRange

/-!
# A single segmented scan, including repeated requests

Records are identified by their original label. Source labels and
request labels can carry the same integer key. A single running total
is reset at key changes. Sorting sources before all equal requests
makes every request read the *same* full sum, including on an absent
key. No uniqueness or injectivity of keys is used.
-/

namespace Fourier.Segmented
open Finset
variable {I A : Type*} [AddCommMonoid A] (key : I → ℤ) (value : I → A)

def step (carry : ℤ × A) (i : I) : ℤ × A :=
  (key i,(if carry.1 = key i then carry.2 else 0) + value i)

def scan (l : List I) := l.scanl (step key value) (0,0)

def segment (k : ℤ) (l : List I) :=
  (l.map fun i => if key i = k then value i else 0).sum

theorem segment_append (k : ℤ) (l r : List I) :
    segment key value k (l ++ r) = segment key value k l + segment key value k r := by
  simp [segment]

theorem segment_zero (k : ℤ) (l : List I) (h : ∀ i ∈ l, key i = k → value i = 0) :
    segment key value k l = 0 := by
  apply List.sum_eq_zero
  intro a ha
  obtain ⟨i,hi,rfl⟩ := List.mem_map.mp ha
  split
  · exact h i hi ‹_›
  · rfl

theorem carry (l : List I) (i : I)
    (h : (l ++ [i]).Pairwise (fun j k => key j ≤ key k)) :
    (l ++ [i]).foldl (step key value) (0,0) =
      (key i,segment key value (key i) (l ++ [i])) := by
  induction l using List.reverseRecOn generalizing i with
  | nil => simp [step,segment]
  | append_singleton l j ih =>
    obtain ⟨hs,_,ht⟩ := List.pairwise_append.mp h
    have hji := ht j (by simp) i (by simp)
    rw [List.foldl_append,ih j hs,List.foldl_cons,List.foldl_nil,step,segment_append _ _ _ (l ++ [j]) [i]]
    simp only [segment,List.map_cons,List.map_nil,List.sum_cons,List.sum_nil,ite_true,add_zero]
    by_cases e : key j = key i
    · simp only [e,ite_true]
    · have q : segment key value (key i) (l ++ [j]) = 0 := by
        apply segment_zero
        intro k hk he
        have le : key k ≤ key j := by
          rcases List.mem_append.mp hk with hk|hk
          · exact (List.pairwise_append.mp hs).2.2 k hk j (by simp)
          · simp only [List.mem_singleton] at hk
            rw [hk]
        omega
      rw [if_neg e]
      exact congrArg (fun z => (key i,z+value i)) q.symm

theorem request (l r : List I) (i : I)
    (h : (l ++ i :: r).Pairwise (fun j k => key j ≤ key k))
    (tail : ∀ j ∈ r, key j = key i → value j = 0) :
    (scan key value (l ++ i :: r))[l.length+1]'(by simp [scan]) =
      (key i,segment key value (key i) (l ++ i :: r)) := by
  have e : l ++ i :: r = (l ++ [i]) ++ r := by simp
  unfold scan
  rw [List.getElem_scanl]
  have t : (l ++ i :: r).take (l.length+1) = l ++ [i] := by
    rw [List.take_append]
    simp
  rw [t,carry key value l i (List.pairwise_append.mp (e ▸ h)).1,e,
    segment_append _ _ _ (l ++ [i]) r,segment_zero _ _ _ _ tail,add_zero]

theorem segment_all [Fintype I] (k : ℤ) (l : List I) (nd : l.Nodup) (all : ∀ i, i ∈ l) :
    segment key value k l = ∑ i, if key i = k then value i else 0 := by
  classical
  rw [segment,←List.sum_toFinset _ nd,show l.toFinset = univ by ext; simp [all]]

/-- Sorting key. Ties among requests or among sources need no order. -/
def priority {X Y : Type*} (i : X ⊕ Y) : ℤ := Sum.elim (fun _ => 0) (fun _ => 1) i

def before {X Y : Type*} (key : X ⊕ Y → ℤ) (i j : X ⊕ Y) : Prop :=
  key i ≤ key j ∧ (key i = key j → priority i ≤ priority j)

variable {X Y : Type*} (src : X → ℤ) (dst : Y → ℤ) (data : X → A)

def keys : X ⊕ Y → ℤ := Sum.elim src dst
def payload : X ⊕ Y → A := Sum.elim data (fun _ => 0)

theorem answer [Fintype X] [Fintype Y] (l r : List (X ⊕ Y)) (j : Y)
    (h : (l ++ .inr j :: r).Pairwise (before (keys src dst)))
    (nd : (l ++ .inr j :: r).Nodup) (all : ∀ i, i ∈ l ++ .inr j :: r) :
    (scan (keys src dst) (payload data) (l ++ .inr j :: r))[l.length+1]'(by simp [scan]) =
      (dst j,∑ i, if src i = dst j then data i else 0) := by
  have hs : (l ++ .inr j :: r).Pairwise (fun i k => keys src dst i ≤ keys src dst k) :=
    h.imp (fun e => e.1)
  have tail (i : X ⊕ Y) (hi : i ∈ r) (he : keys src dst i = keys src dst (.inr j)) :
      payload data i = 0 := by
    have t := (List.pairwise_cons.mp (List.pairwise_append.mp h).2.1).1 i hi
    have hp := t.2 he.symm
    cases i with
    | inr => rfl
    | inl => exact (show ¬(1:ℤ) ≤ 0 by decide).elim hp
  rw [request _ _ l r _ hs tail,segment_all _ _ _ _ nd all,Fintype.sum_sum_type]
  simp [keys,payload]

end Fourier.Segmented
