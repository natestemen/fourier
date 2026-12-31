import Fourier.StaircaseRoutingIntervals

/-!
# Routing result for compiled per-node request programs

The inputs here are the circuit trees and local conditions on the name
programs. The interval compiler constructs the gather records from the
start, length, offset and blank name at each public slot. The name tape
can keep a complete path of name banks, including the Boolean work slots.
-/

namespace Fourier.Staircase.Routing
open CliffordT

variable {n m r s k D C e : ℕ}

def nameRoom (s k D C : ℕ) :=
  stack k (height s k) s * ((C+252)*D^4)

theorem nameRoom_bound (hk : 0 < k) (hs : k ≤ s) (D C : ℕ) :
    nameRoom s k D C ≤ 3*s*((C+252)*D^4) :=
  Nat.mul_le_mul_right _ (stack_bound hk hs)

theorem wires_bound (hk : 0 < k) (hs : k ≤ s) (hm : m ≤ 4*s) (hr : r ≤ D)
    (n C : ℕ) :
    n + nameRoom s k D C + tape s D C + m*r ≤ n + s*((4*C+1008)*D^4) := by
  have h₁ := nameRoom_bound hk hs D C
  have h₂ := Nat.mul_le_mul hm (hr.trans (Nat.le_self_pow (by decide : 4 ≠ 0) _))
  unfold tape
  linarith only [h₁,h₂]

theorem no_padding (t : ℕ) {extra : List (Event m r)}
    (empty : ∀ a ∈ extra, a.word = []) : direct t extra = [] := by
  induction extra with
  | nil => rfl
  | cons a extra ih =>
    rw [direct_cons,Event.direct,empty a List.mem_cons_self,
      ih (fun b hb => empty b (List.mem_cons_of_mem _ hb))]
    rfl

/-- A legal name schedule for a prescribed list of operations, padded
only with empty circuits. -/
def Executes (ts : List (Batch n m r D C s k)) (x : Bits n) (es : List (Event m r)) : Prop :=
  ∃ extra, Legal x ts (es ++ extra) ∧ ∀ a ∈ extra, a.word = []

variable {ts : List (Batch n m r D C s k)} {x : Bits n} {es : List (Event m r)}

theorem Executes.count (a : Executes ts x es) : es.length ≤ ts.length * span s k := by
  obtain ⟨_,law,_⟩ := a
  rw [←law.count,List.length_append]
  exact Nat.le_add_right _ _

theorem Executes.correct (a : Executes ts x es) (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s) :
    Same m r (tape s D C) x (emit capacity hk hs ts) (direct (n+tape s D C) es) := by
  obtain ⟨_,law,empty⟩ := a
  have run := law.correct capacity hk hs
  rwa [direct_append,no_padding _ empty,List.append_nil] at run

theorem Executes.events (a : Executes ts x es) :
    Routing.events ts = (es.map (fun e => e.word.length)).sum := by
  obtain ⟨_,law,empty⟩ := a
  rw [law.price 0,direct_append,no_padding _ empty,List.append_nil,direct_length]

/-- The circuit tree and the emitted word are common to every control
value in the sum. Addresses and payloads can be entangled. -/
theorem coherent {ι : Type*} [Fintype ι] (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (ts : List (Batch n m r D C s k)) (x : ι → Bits n)
    (y : ι → ℕ → Bits r) (a : ι → ℂ) (es : ι → List (Event m r))
    (laws : ∀ i, Executes ts (x i) (es i)) :
    eval (emit capacity hk hs ts)
        (∑ i, a i • ket (image m (tape s D C) (x i) (y i))) =
      ∑ i, a i • eval (direct (n+tape s D C) (es i))
        (ket (image m (tape s D C) (x i) (y i))) := by
  rw [map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,(laws i).correct capacity hk hs]

/-- One word and one space allocation. The size parameter `n` counts the
input controls and descriptors. The wire bound also includes the labels
kept along the live path, all the gathering scratch, and the data bank.
The gate count charges each occurrence of every event word. -/
theorem compiled (hk : 0 < k) (hs : k ≤ s) (hm : k ≤ m) (hm' : m ≤ 4*s)
    (hr : r ≤ D) (hd : height s k + 1 ≤ D)
    (ts : List (Batch (n+nameRoom s k D C) m r D C s k))
    (cnt : ts.length = groups s k e) (x : Bits (n+nameRoom s k D C))
    (es : List (Event m r)) (size : es.length = e) (law : Executes ts x es) :
    let u := n+nameRoom s k D C
    let gs := emit hm hk hs ts
    Same m r (tape s D C) x gs (direct (u+tape s D C) es) ∧
    gs.length ≤ (es.map (fun e => e.word.length)).sum +
      2*(s+e*k)*((180*C+50000)*D^5) ∧
    u + tape s D C + m*r ≤ n + s*((4*C+1008)*D^4) ∧
    e ≤ ts.length * span s k ∧ ts.length * span s k < e + span s k := by
  have cost := (resources hm hk hs hd ts cnt).1
  rw [law.events] at cost
  refine ⟨law.correct hm hk hs,cost,wires_bound hk hs hm' hr n C,?_,?_⟩
  · exact size ▸ law.count
  · rw [cnt]
    exact (group_cover _ _ _).2

end Fourier.Staircase.Routing
