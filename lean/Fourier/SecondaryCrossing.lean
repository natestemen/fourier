import Fourier.SecondaryReach

/-!
# Signed inputs at every scheduled band crossing

The splitting argument ranges over the actual public schedule and
each move of each stage, including the reversed collection stages.
Both participating bands are in copies of the required reading
seeds immediately before the exchange. Thus every run has its
claimed character, with no uncontrolled choice of phase.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents Contents.Reading.Bank Carrier.Circuit

variable {s j : ℕ} {prev : List Stage} {q : Slot → Bool} {ms : List Move}
  {p : List Slot} {x y : Slot}

def Occurs (s j : ℕ) (prev : List Stage) (q : Slot → Bool) (ms : List Move) (m : Move) :=
  ∃ ss ns, schedule s j = prev ++ ⟨q,ms ++ m :: ns⟩ :: ss

def marked (q : Slot → Bool) (ms : List Move) := ms.map (Crossing.mk q)

theorem marked_map (q : Slot → Bool) (ms : List Move) :
    (marked q ms).map Crossing.move = ms := by simp [marked,Function.comp_def]

theorem Trace.head {xs ys : List Slot} (t : Trace xs (⟨p,x,y⟩ :: ms) ys) :
    ∃ r, xs = p ++ x :: y :: r := by
  cases t
  exact ⟨_,rfl⟩

theorem Occurs.split (h : Occurs s j prev q ms ⟨p,x,y⟩) :
    ∃ ys r, Sweep (initial false s j) prev ys ∧
      Trace ys ((marked q ms).map Crossing.move) (p ++ x :: y :: r) ∧
      (∀ c ∈ marked q ms, c.Mixed) ∧ (Crossing.mk q ⟨p,x,y⟩).Mixed := by
  obtain ⟨ss,ns,e⟩ := h
  have sch := sweep s j
  rw [e] at sch
  have t := sch.trace
  rw [moves_append] at t
  obtain ⟨done,rest⟩ := t.split
  have tail : Trace (advance (initial false s j) (moves prev))
      (ms ++ ⟨p,x,y⟩ :: (ns ++ moves ss)) (initial true s j) := by
    simpa only [moves,List.flatMap_cons,List.append_assoc,List.cons_append] using rest
  obtain ⟨part,last⟩ := tail.split
  obtain ⟨r,eq⟩ := last.head
  have mix : (Stage.mk q (ms ++ ⟨p,x,y⟩ :: ns)).Mixed :=
    sch.mixed _ (List.mem_append.mpr (Or.inr List.mem_cons_self))
  refine ⟨_,r,⟨done,fun a ha => sch.mixed a (List.mem_append.mpr (Or.inl ha))⟩,
    ?_,?_,mix _ (List.mem_append.mpr (Or.inr List.mem_cons_self))⟩
  · rw [marked_map,← eq]
    exact part
  · intro c hc
    obtain ⟨m,hm,rfl⟩ := List.mem_map.mp hc
    exact mix m (List.mem_append.mpr (Or.inl hm))

namespace Chunks

variable {N v : ℕ} {P : Plan N} {X : Type} (D : Action N X)
    (m : File P v j) (full : Full m)

theorem tag_of_mem {u : Slot} (h : u ∈ initial false s j) :
    ∃ (i : Key j) (l : ℕ), l < s ∧ u = tag i l := by
  have b : u.chunk ∈ List.range j ∧ u.band ∈ List.range s :=
    (List.mem_append.mp h).elim (fun t => (rows_slots t).2) (fun t => (rows_slots t).2)
  exact ⟨(u.side,⟨u.chunk,List.mem_range.mp b.1⟩),u.band,List.mem_range.mp b.2,rfl⟩

def AtSeed (A : Shapes P v j) (current : List Slot) (u : Slot) (b : Bool) (z : X → ℂ) : Prop :=
  ∃ (i : Key j) (l : ℕ) (μ : Shape (volume A u)), u = tag i l ∧
    μ.val = Reading.block (A i.1 i.2) l ∧
    Seeds.Seeded (carriers D P.a (volume A) current u) μ b z

def atMove (s : ℕ) (prev : List Stage) (q : Slot → Bool) (ms : List Move) (z : X → ℂ) :=
  reach D (savedShapes m full) P.a (initial false s j) prev q (marked q ms)
    (store 0 (family P v D false) (keys j) z m)

theorem ready (law : Law D) (stop : v < 2^s) (cov : Covers P s j (volume (savedShapes m full)))
    (h : Occurs s j prev q ms ⟨p,x,y⟩) (z : X → ℂ) :
    let A := savedShapes m full
    let input := atMove D m full s prev q ms z
    ∃ r, (p ++ x :: y :: r).Nodup ∧ P.a + width (volume A) (p ++ x :: y :: r) ≤ N ∧
      AtSeed D A (p ++ x :: y :: r) x (q x) input ∧
      AtSeed D A (p ++ x :: y :: r) y (q y) input ∧
      (Crossing.mk q ⟨p,x,y⟩).Mixed := by
  obtain ⟨ys,r,done,part,mix,signs⟩ := h.split
  have both (u : Slot) (mem : u ∈ p ++ x :: y :: r) :
      AtSeed D (savedShapes m full) (p ++ x :: y :: r) u (q u)
        (atMove D m full s prev q ms z) := by
    have original := (done.trace.append part).perm.mem_iff.mpr mem
    obtain ⟨i,l,lt,rfl⟩ := tag_of_mem original
    obtain ⟨μ,eq,prep⟩ := prepared_band m full law stop cov i lt z
    exact ⟨i,l,μ,rfl,eq,reach_prepared D _ law (Secondary.unique _ _ _)
      (width_fit _ cov) done part mix q mem prep⟩
  have perm := (done.trace.append part).perm
  exact ⟨r,perm.nodup_iff.mp (Secondary.unique _ _ _),
    by rw [← width_perm _ perm];exact width_fit _ cov,
    both x (by simp),both y (by simp),signs⟩

end Chunks
end Fourier.Secondary
