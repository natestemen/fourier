import Fourier.StaircaseRoutingShared
import Fourier.StaircaseRouting

/-!
# Public routing trees and their emitted words

Every node contains a concrete Boolean program producing its request
records from the fixed control register. Each request program and each
gather has a public capacity, independent of the actual number of names.
One sufficiently large clean tape serves every node.
-/

namespace Fourier.Staircase.Routing
open CliffordT CliffordT.Boolean.Arithmetic

/-- A node scans `t` slots in the current prefix. The entire physical
bank has `m` slots, including any auxiliary blanks and dyadic padding. -/
structure Node (n m r D C t : ℕ) where
  h : ℕ
  d : ℕ
  b : ℕ
  k : ℕ
  data : Gather.Bank n k h d b
  fit : Join.Sizes t D C h d b r k
  cap : 2^h ≤ m

def tape (s D C : ℕ) := s * ((C+248)*D^4)
def rate (D C : ℕ) := (180*C+50000)*D^4

/-- A separate word on control wires may materialize the sorted names
for a pair of children. Its inverse is charged as well. -/
structure Prepare (n t D C : ℕ) where
  word : Circuit n
  bound : 2 * word.length ≤ t * ((120*C+34800)*D^4)

variable {n m r D C t h k s : ℕ}

namespace Node
variable (N : Node n m r D C t)

def aux := Join.scratch N.h N.d N.b N.k

theorem fits (small : t ≤ s) : N.aux ≤ tape s D C :=
  N.fit.memory.trans (Nat.mul_le_mul_right _ small)

def gates := 2 * (Join.move N.data r).length

def word (small : t ≤ s) : Circuit (n+tape s D C + m*r) :=
  Join.onBank N.data r (N.fits small) N.cap

theorem price : N.gates ≤ t * ((60*C+15200)*D^4) := by
  have hh := N.fit.work_placed N.data (N.fits (le_refl t)) N.cap
  rwa [Join.onBank,place_length] at hh

theorem size (small : t ≤ s) : 2 * (N.word small).length = N.gates := by
  rw [word,Join.onBank,place_length]; rfl

def route (x : Bits n) := Join.route N.data x

theorem moves (small : t ≤ s) (x : Bits n) (zero : N.data.tape.values x N.data.z = false) :
    Moves (r := r) m (tape s D C) x (N.route x) (N.word small) :=
  Join.onBank_moves _ _ zero _ _ _

end Node

/-- A complete dyadic group of events, each with `k` operand slots.
The two subtrees have identical public capacity. -/
inductive Tree (n m r D C k : ℕ) : ℕ → ℕ → Type where
  | leaf {t} (N : Node n m r D C t) (w : Circuit (k*r)) : Tree n m r D C k 0 t
  | split {h t} (N : Node n m r D C t) (A : Prepare n t D C)
      (left right : Tree n m r D C k h (2^(h+1)*k)) : Tree n m r D C k (h+1) t

namespace Tree

def routing : {h t : ℕ} → Tree n m r D C k h t → ℕ
  | _, _, .leaf N _ => N.gates
  | _, _, .split N A l r => (N.gates + 2*A.word.length) + routing l + routing r

def events : {h t : ℕ} → Tree n m r D C k h t → ℕ
  | _, _, .leaf _ w => w.length
  | _, _, .split _ _ l r => events l + events r

def peak : {h t : ℕ} → Tree n m r D C k h t → ℕ
  | _, _, .leaf N _ => N.aux
  | _, _, .split N _ l r => N.aux + max (peak l) (peak r)

theorem account (T : Tree n m r D C k h t) :
    Group k (rate D C) ((C+248)*D^4) h t T.routing T.peak := by
  induction T with
  | @leaf t N w =>
    refine .leaf (N.price.trans ?_) N.fit.memory
    unfold rate
    exact Nat.mul_le_mul_left _ (Nat.mul_le_mul_right _ (by omega))
  | split N A _ _ ihl ihr =>
    refine .split ((Nat.add_le_add N.price A.bound).trans ?_) N.fit.memory ihl ihr
    unfold rate
    exact le_of_eq (by ring)

private theorem smaller (h k : ℕ) : 2^h*k ≤ 2^(h+1)*k :=
  Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))

def emit (capacity : k ≤ m) : {h t : ℕ} → Tree n m r D C k h t →
    2^h*k ≤ t → t ≤ s → Circuit (n+tape s D C + m*r)
  | _, _, .leaf N w, _, small =>
    N.word small ++ place (wires (n+tape s D C) r (front capacity)) w ++
      CliffordT.reverse (N.word small)
  | h+1, _, .split N A l q, room, small =>
    let next := room.trans small
    let labels := Boolean.onFront (tape s D C) (m*r) A.word
    let children := emit capacity l (smaller h k) next ++ emit capacity q (smaller h k) next
    N.word small ++ (labels ++ children ++ CliffordT.reverse labels) ++
      CliffordT.reverse (N.word small)

theorem length (capacity : k ≤ m) (T : Tree n m r D C k h t)
    (room : 2^h*k ≤ t) (small : t ≤ s) :
    (T.emit capacity room small).length = T.routing + T.events := by
  induction T with
  | leaf N w =>
    rw [emit,List.length_append,List.length_append,place_length,reverse_length,routing,events]
    have := N.size small
    omega
  | split N _ _ _ ihl ihr =>
    rw [emit,List.length_append,List.length_append,List.length_append,List.length_append,
      List.length_append,reverse_length,reverse_length,Boolean.onFront_size,ihl,ihr,routing,events]
    have := N.size small
    omega

end Tree

abbrev Batch (n m r D C s k : ℕ) := Tree n m r D C k (height s k) s

def routing (ts : List (Batch n m r D C s k)) := (ts.map Tree.routing).sum
def events (ts : List (Batch n m r D C s k)) := (ts.map Tree.events).sum

def peak : List (Batch n m r D C s k) → ℕ
  | [] => 0
  | t::ts => max t.peak (peak ts)

theorem account (ts : List (Batch n m r D C s k)) :
    Sequence s k (rate D C) ((C+248)*D^4) ts.length (routing ts) (peak ts) := by
  induction ts with
  | nil => exact .empty
  | cons t ts ih => exact .cons t.account ih

def emit (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (ts : List (Batch n m r D C s k)) : Circuit (n+tape s D C + m*r) :=
  ts.flatMap fun T => T.emit capacity (span_bounds hk hs).1 le_rfl

theorem emit_length (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (ts : List (Batch n m r D C s k)) :
    (emit capacity hk hs ts).length = routing ts + events ts := by
  induction ts with
  | nil => rfl
  | cons t ts ih =>
    rw [emit,List.flatMap_cons,List.length_append,Tree.length]
    unfold emit at ih
    rw [ih]
    simp only [routing,events,List.map_cons,List.sum_cons]
    omega

/-- The total physical gate count includes the event words. The
separate scratch bound even allows each ancestor to retain its own
workspace instead of erasing it before entering the next child. -/
theorem resources {e : ℕ} (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s)
    (hd : height s k + 1 ≤ D)
    (ts : List (Batch n m r D C s k)) (cnt : ts.length = groups s k e) :
    (emit capacity hk hs ts).length ≤ events ts + 2*(s+e*k)*((180*C+50000)*D^5) ∧
    peak ts ≤ 3*s*((C+248)*D^4) := by
  have seq := account ts
  rw [cnt] at seq
  obtain ⟨g,p⟩ := Sequence.resources (A := 180*C+50000) (B := C+248) hk hs hd seq
  rw [emit_length,Nat.add_comm]
  exact ⟨Nat.add_le_add_left g _,p⟩

end Fourier.Staircase.Routing
