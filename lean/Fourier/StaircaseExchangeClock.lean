import Fourier.StaircaseExchangeExpansion

/-!
# The public sequence of child lists and local slot charges

The two levels of synchronization give a single clock for the whole
word. Each entry fixes the ordered children and the local error charge
for that piece. Registers and gate words remain private to the
implementation; no shape label occurs in the clock.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open Stream

abbrev Clock := List (List Call × ℕ)

variable {η : Type} {q b m x d : ℕ}

def clock (xs : Tape q) : Clock := xs.map fun e => (e.kids,e.ticks)

theorem clock_append (xs ys : Tape q) : clock (xs ++ ys) = clock xs ++ clock ys :=
  List.map_append

def slotClock (m b : ℕ) (active : Clock) (r : Option Request) : Clock :=
  (r.toList.flatMap (Request.calls m (blockWidth b) []),1) ::
    match r with
    | some .active => active
    | _ => []

def stageClock (m b x : ℕ) (active : Clock) (rs : List (Option Request)) : Clock :=
  [(ends b m x,1)] ++ rs.flatMap (slotClock m b active) ++ [(ends b m x,1)]

theorem Stage.middle_clock (S : Stage q) (f : Job → Tape q) (es : List Event)
    (active : Clock) (ok : ∀ t ∈ cuts es, clock (f t) = active) :
    clock (S.middle f m b es) = (es.map Event.mark).flatMap (slotClock m b active) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    have eq : cuts (e::es) = (cut? e).toList ++ cuts es := by
      rw [cuts,List.filterMap_cons];cases cut? e <;> rfl
    rw [eq] at ok
    have first : clock (⟨S.localWord e,pre m b e,1⟩ :: sub f e) =
        slotClock m b active e.mark := by
      cases e with
      | cut t =>
        have h := ok t List.mem_cons_self
        rw [clock,List.map_cons,← clock]
        change _ :: clock (f t) = _
        rw [h];rfl
      | _ => rfl
    rw [middle,List.flatMap_cons,clock_append,← middle,first,
      ih (fun t ht => ok t (List.mem_append_right _ ht)),List.map_cons,List.flatMap_cons]

theorem Stage.tape_clock (S : Stage q) (f : Job → Tape q) (active : Clock)
    (ok : ∀ t ∈ cuts S.events, clock (f t) = active) :
    clock (S.tape f m b x) = stageClock m b x active (S.events.map Event.mark) := by
  rw [tape,clock_append,clock_append,middle_clock _ _ _ active ok]
  rfl

def openClock (b m x : ℕ) : Clock :=
  [([],2*bits b m)] ++ stageClock m b x [] (innerLayout b x) ++ [([],0),([],2*bits b m)]

theorem OpenWord.clock_eq {o : OpenWord η q b m} (hx : x ≤ b) (big : M ≤ b)
    (a : o.Cells x d) : clock (o.tape x) = openClock b m x := by
  unfold tape
  rw [clock_append,clock_append,Stage.tape_clock _ _ [] (fun _ _ => rfl),(o.calls hx big a).1]
  rfl

def publicClock (b m x : ℕ) := stageClock m b x (openClock b m x) (outerLayout b m x)

theorem Program.clock_eq {o : Program η q b m} (hx : x ≤ b) (big : M ≤ b)
    (wide : b ≤ m) (dense : m^3 < b^8) (a : o.Cells x d) :
    clock (o.tape x) = publicClock b m x := by
  rw [tape,Stage.tape_clock _ _ (openClock b m x)
    (fun t ht => OpenWord.clock_eq hx big (a.cut t ht)),(o.calls hx big wide dense a).1]
  rfl

theorem Program.public_bound {o : Program η q b m} (hx : x ≤ b) (big : M ≤ b)
    (wide : b ≤ m) (dense : m^3 < b^8) (a : o.Cells x d) {N : ℕ} (cap : b ≤ N) :
    FitsCalls (call b m) ((publicClock b m x).flatMap Prod.fst) ∧
    ((publicClock b m x).map Prod.snd).sum = fee b m x ∧
    ((publicClock b m x).map Prod.snd).sum ≤ (N+1)^4 := by
  rw [← Program.clock_eq hx big wide dense a,clock,List.flatMap_map,List.map_map]
  exact ⟨o.tape_kids hx big wide dense a,o.tape_ticks hx big wide dense a,
    Program.tape_bound hx big wide dense a cap⟩

end Fourier.Staircase.Exchange.Budget
