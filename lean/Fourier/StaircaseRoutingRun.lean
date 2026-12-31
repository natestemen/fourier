import Fourier.StaircaseRoutingTree

/-!
# Correctness of the emitted routing schedule

The hypotheses on the name programs are local statements about classical
input bits. At an internal node every occurrence must be represented and
the total number of request slots must fit. At a leaf the weights put the
operands in their prescribed order. The same emitted word handles all
admissible control values.
-/

namespace Fourier.Staircase.Routing
open CliffordT

variable {n m r D C t h k s : ℕ} {x : Bits n} {es fs : List (Event m r)}

namespace Node
variable {N : Node n m r D C t}

def Cover (N : Node n m r D C t) (x : Bits n) (u : ℕ) (es : List (Event m r)) : Prop :=
  ∃ (l : ℕ) (slot : Fin l ↪ Fin (2^N.h)) (addr : Fin l → Fin (2^N.h)) (w : Fin l → ℕ),
    l ≤ u ∧ Join.Requests N.data x slot addr w ∧
      ∀ e ∈ es, ∀ i, ∃ j, (addr j).val = (e.addr i).val

theorem Cover.zero {u : ℕ} (p : N.Cover x u es) : N.data.tape.values x N.data.z = false := by
  obtain ⟨_,_,_,_,_,a,_⟩ := p
  exact a.zero

private theorem below (N : Node n m r D C t) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) (i : ℕ) :
    N.route x i < m ↔ i < m := by
  by_cases hi : 2^N.h ≤ i
  · rw [route,Join.fixed N.data x hz i hi]
  · exact iff_of_true (((Join.route_lt N.data x hz i).mpr (by omega)).trans_le N.cap)
      ((lt_of_not_ge hi).trans_le N.cap)

def order (N : Node n m r D C t) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) : Equiv.Perm (Fin m) where
  toFun i := ⟨N.route x i,(N.below x hz i).mpr i.isLt⟩
  invFun i := ⟨(N.route x).symm i,(N.below x hz _).mp (by simp)⟩
  left_inv i := Fin.ext ((N.route x).symm_apply_apply _)
  right_inv i := Fin.ext ((N.route x).apply_symm_apply _)

def shifted (N : Node n m r D C t) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) (e : Event m r) : Event m r :=
  ⟨e.arity,e.addr.trans (N.order x hz).symm.toEmbedding,e.word⟩

theorem relabel (N : Node n m r D C t) (x : Bits n)
    (hz : N.data.tape.values x N.data.z = false) (es : List (Event m r)) :
    Relabel (N.route x) es (es.map (N.shifted x hz)) := by
  induction es with
  | nil => exact .nil
  | cons e es ih =>
    exact .cons (fun i => (N.route x).apply_symm_apply (e.addr i).val) ih

/-- This is a capacity statement, even if the two children request the
same records. No comparison of the numbers of distinct names is needed. -/
theorem Cover.prefix {u : ℕ} (p : N.Cover x u es) (e : Event m r) (he : e ∈ es)
    (i : Fin e.arity) : ((N.shifted x p.zero e).addr i).val < u := by
  obtain ⟨l,slot,addr,w,cap,a,all⟩ := p
  obtain ⟨j,hj⟩ := all e he i
  change (Join.route N.data x).symm (e.addr i).val < u
  rw [←hj]
  exact (a.compressed j).trans_le cap

end Node

namespace Tree

inductive Legal : Bits n → {h t : ℕ} → Tree n m r D C k h t → List (Event m r) → Prop where
  | leaf {x : Bits n} {t} (N : Node n m r D C t) (w : Circuit (k*r))
      {slot addr : Fin k ↪ Fin (2^N.h)} {weight : Fin k → ℕ}
      (a : Join.Requests N.data x slot addr weight) (dec : StrictAnti weight) :
      Legal x (.leaf N w) [⟨k,addr.trans (front N.cap),w⟩]
  | split {x z : Bits n} {h t} {N : Node n m r D C t} {A : Prepare n t D C}
      {l q : Tree n m r D C k h (2^(h+1)*k)}
      {es fs : List (Event m r)}
      (p : N.Cover x (2^(h+1)*k) (es++fs))
      (labels : eval A.word (ket x) = ket z)
      (left : Legal z l (es.map (N.shifted x p.zero)))
      (right : Legal z q (fs.map (N.shifted x p.zero))) :
      Legal x (.split N A l q) (es++fs)

variable {T : Tree n m r D C k h t}

theorem Legal.count (a : T.Legal x es) : es.length = 2^h := by
  induction a with
  | leaf => rfl
  | split _ _ _ _ ihl ihr =>
    rw [List.length_map] at ihl ihr
    rw [List.length_append,ihl,ihr,pow_succ,Nat.mul_two]

theorem Legal.price (a : T.Legal x es) (b : ℕ) : T.events = (direct b es).length := by
  induction a with
  | leaf => simp [events,direct,Event.direct]
  | @split x z h t N A _ _ es fs p _ _ _ ihl ihr =>
    rw [events,direct_append,List.length_append,ihl,ihr,
      ←(N.relabel x p.zero es).length_eq,←(N.relabel x p.zero fs).length_eq]

theorem Legal.correct (a : T.Legal x es) (capacity : k ≤ m)
    (room : 2^h*k ≤ t) (small : t ≤ s) :
    Same m r (tape s D C) x (T.emit capacity room small) (direct (n+tape s D C) es) := by
  induction a with
  | @leaf x t N w slot addr weight a dec =>
    intro y
    rw [emit,direct_cons,show direct (n+tape s D C) ([] : List (Event m r)) = [] by rfl,
      List.append_nil]
    refine (N.moves small x a.zero).conjugate (addr.trans (front N.cap)) (front capacity)
      ?_ w y
    intro i
    have hi : (N.route x).symm (addr i).val = i.val := a.prescribed addr.injective dec i
    exact (congrArg (N.route x) hi).symm.trans ((N.route x).apply_symm_apply _)
  | @split x z h t N A l q es fs p labels _ _ ihl ihr =>
    rw [emit]
    have next : 2^h*k ≤ 2^(h+1)*k :=
      Nat.mul_le_mul_right _ (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))
    have pair := (ihl next (room.trans small)).compose (ihr next (room.trans small))
    rw [←List.map_append] at pair
    exact (N.relabel x p.zero (es++fs)).wrap (N.moves small x p.zero)
      (pair.prepare labels)

end Tree

/-- An ordered sequence of consecutive groups. -/
inductive Legal (x : Bits n) : List (Batch n m r D C s k) → List (Event m r) → Prop where
  | nil : Legal x [] []
  | cons {t : Batch n m r D C s k} {ts es fs}
      (first : t.Legal x es) (rest : Legal x ts fs) : Legal x (t::ts) (es++fs)

variable {ts : List (Batch n m r D C s k)}

theorem Legal.count (a : Legal x ts es) : es.length = ts.length * span s k := by
  induction a with
  | nil => simp
  | cons first _ ih =>
    rw [List.length_append,first.count,ih,List.length_cons,Nat.succ_mul,Nat.add_comm]
    rfl

theorem Legal.price (a : Legal x ts es) (b : ℕ) : events ts = (direct b es).length := by
  induction a with
  | nil => rfl
  | cons first _ ih =>
    rw [direct_append,List.length_append,←first.price,←ih]
    rfl

theorem Legal.correct (a : Legal x ts es) (capacity : k ≤ m) (hk : 0 < k) (hs : k ≤ s) :
    Same m r (tape s D C) x (emit capacity hk hs ts) (direct (n+tape s D C) es) := by
  induction a with
  | nil => exact fun _ => rfl
  | cons first _ ih =>
    rw [emit,List.flatMap_cons]
    exact (first.correct capacity (span_bounds hk hs).1 le_rfl).compose ih

end Fourier.Staircase.Routing
