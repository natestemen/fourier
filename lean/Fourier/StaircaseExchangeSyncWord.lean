import Fourier.StaircaseExchangeSyncStage

/-!
# Synchronized exchange word

All prices here are per slot, with the public schedule recovered from
the same saved shapes as in the exact action. The ordinary sweep has
no further cuts, so this construction terminates after one nesting.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open Contents Secondary CliffordT Stream Primary
open Young.Cut.Panel (Plan)

variable {η : Type} {N n b x m d : ℕ} {P : Plan N}

structure OpenWord.Cells (o : OpenWord η n b m) (x d : ℕ) : Prop where
  shape : ∃ (N : ℕ) (P : Plan N) (A : Shapes P (blockWidth b) (chunks b)),
    o.stage.events = innerSync b x A
  active : o.stage.Cells b m d
  left : ∀ i ∈ Array.order (slots b m) (steps b m), (o.left i).length ≤ ambient m*d
  right : ∀ i ∈ Array.order (slots b m) (steps b m), (o.right i).length ≤ ambient m*d

variable {o : OpenWord η n b m}

theorem OpenWord.calls (hx : x ≤ b) (big : M ≤ b) (a : o.Cells x d) :
    o.stage.events.map Event.mark = innerLayout b x ∧
      scan m b x [] o.stage.events = insideCalls m b x := by
  obtain ⟨N,P,A,eq⟩ := a.shape
  rw [eq]
  exact ⟨inner_layout hx big A,sync_active _ _ _ A⟩

theorem OpenWord.synced (hx : x ≤ b) (big : M ≤ b) (a : o.Cells x d) :
    o.word.length ≤ openCap b m (expansion*d) := by
  obtain ⟨N,P,A,eq⟩ := a.shape
  have hp : 0 < M := by decide
  have hb := hp.trans_le big
  have pos : 0 < activeCount b := by unfold activeCount;positivity
  have sub := o.stage.synced (cut := fun _ => []) (h := 0) a.active
    (inner_schedule A hx big) pos eq (by simp)
  rw [Nat.zero_mul,Nat.add_zero] at sub
  apply (Array.sandwich_cost (active := o.stage.program (fun _ => [])) o.packet
    a.left a.right).trans
  rw [openCap,pending,Pending.word_cost,bits]
  have d' := Nat.le_mul_of_pos_left d expansion_pos
  apply (Nat.add_le_add_right (Nat.add_le_add
    (Nat.mul_le_mul_left (4*slots b m*steps b m) (Nat.mul_le_mul_left (ambient m) d')) sub) _).trans
  exact le_of_eq (by ring)

structure Program.Cells (p : Program η n b m) (x d : ℕ) : Prop where
  shape : ∃ (N : ℕ) (P : Plan N) (A : Shapes P (blockWidth b) (chunks b)),
    p.stage.events = outerSync b m x A
  primary : p.stage.Cells b m d
  cut : ∀ t ∈ cuts p.stage.events, (p.tie t).Cells x d

variable {p : Program η n b m}

theorem Program.calls (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (a : p.Cells x d) :
    p.stage.events.map Event.mark = outerLayout b m x ∧
    FitsCalls (call b m) (scan m b x (insideCalls m b x) p.stage.events) ∧
    ∀ t ∈ cuts p.stage.events, (p.tie t).stage.events.map Event.mark = innerLayout b x ∧
      scan m b x [] (p.tie t).stage.events = insideCalls m b x := by
  refine ⟨?_,?_,fun t ht => OpenWord.calls hx big (a.cut t ht)⟩
  · obtain ⟨N,P,A,eq⟩ := a.shape
    rw [eq];exact outer_layout hx big wide A
  · obtain ⟨N,P,A,eq⟩ := a.shape
    rw [eq];exact sync_fits hx big dense A

theorem Program.synced (hx : x ≤ b) (big : M ≤ b) (wide : b ≤ m)
    (a : p.Cells x d) (pos : 0 < d) :
    p.word.length ≤ units b m*(expansion*d) := by
  obtain ⟨N,P,A,eq⟩ := a.shape
  have hp : 0 < M := by decide
  have hb := hp.trans_le big
  have full : 0 < count b := by unfold count;positivity
  apply (p.stage.synced (cut := fun t => (p.tie t).word) a.primary (outer_schedule A hx big wide)
    full eq (fun t ht => OpenWord.synced hx big (a.cut t ht))).trans
  have extra := Nat.le_mul_of_pos_right (2*(pending b m).length) (Nat.mul_pos expansion_pos pos)
  unfold units openCap volume regular
  linarith only [extra]

end Fourier.Staircase.Exchange.Budget
