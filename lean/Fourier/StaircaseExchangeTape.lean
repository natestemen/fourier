import Fourier.StaircaseExchangeSyncWord

/-!
# Ordered pieces of an exchange invocation

Each piece records its emitted word, its child requests in order, and
its local approximation budget in slots. The cut event itself can run
local bookkeeping. Its open sweep and secondary pieces are inserted
immediately afterwards. Both end scans include their extraction calls.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT Stream

variable {n b m x : ℕ}

structure Piece (n : ℕ) where
  word : Circuit n
  kids : List Call
  ticks : ℕ

abbrev Tape (n : ℕ) := List (Piece n)

def words (xs : Tape n) := xs.flatMap Piece.word
def kids (xs : Tape n) := xs.flatMap Piece.kids
def ticks (xs : Tape n) := (xs.map Piece.ticks).sum

theorem words_append (xs ys : Tape n) : words (xs ++ ys) = words xs ++ words ys :=
  List.flatMap_append

theorem kids_append (xs ys : Tape n) : kids (xs ++ ys) = kids xs ++ kids ys :=
  List.flatMap_append

theorem ticks_append (xs ys : Tape n) : ticks (xs ++ ys) = ticks xs + ticks ys := by
  rw [ticks,List.map_append,List.sum_append];rfl

def ends (b m x : ℕ) :=
  copies (enabled (pad x b (blockWidth b)) (chunks b)).length (Staircase.pair m (blockWidth b))

def pre (m b : ℕ) (e : Event) :=
  e.mark.toList.flatMap (Request.calls m (blockWidth b) [])

def sub (f : Job → Tape n) (e : Event) :=
  match cut? e with
  | none => []
  | some t => f t

namespace Stage

variable (S : Stage n) (f : Job → Tape n) (es : List Event)

def middle (m b : ℕ) (es : List Event) : Tape n :=
  es.flatMap fun e => ⟨S.localWord e, pre m b e, 1⟩ :: sub f e

def tape (m b x : ℕ) : Tape n :=
  [⟨S.first,ends b m x,1⟩] ++ S.middle f m b S.events ++ [⟨S.last,ends b m x,1⟩]

theorem middle_words : words (S.middle f m b es) = S.body (fun t => words (f t)) es := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    rw [middle,List.flatMap_cons,words_append,← middle,ih]
    simp only [body,List.flatMap_cons]
    have eq : words (sub f e) = extra (fun t => words (f t)) e := by
      rw [sub,extra]
      cases cut? e <;> rfl
    rw [words,List.flatMap_cons,← words,eq,List.append_assoc]

theorem tape_words : words (S.tape f m b x) = S.program (fun t => words (f t)) := by
  rw [tape,words_append,words_append,middle_words,program]
  simp only [words,List.flatMap_singleton]

theorem middle_kids (cs : List Call) (ok : ∀ t ∈ cuts es, kids (f t) = cs) :
    kids (S.middle f m b es) = (marks es).flatMap (Request.calls m (blockWidth b) cs) := by
  induction es with
  | nil => rfl
  | cons e es ih =>
    have eq : cuts (e::es) = (cut? e).toList ++ cuts es := by
      rw [cuts,List.filterMap_cons];cases cut? e <;> rfl
    rw [eq] at ok
    have head : kids (⟨S.localWord e,pre m b e,1⟩ :: sub f e) =
        e.mark.toList.flatMap (Request.calls m (blockWidth b) cs) := by
      cases e with
      | cut t =>
        have h := ok t List.mem_cons_self
        simpa [kids,sub,cut?,pre,Event.mark,Request.calls] using h
      | _ => simp [kids,sub,cut?,pre,Event.mark,Request.calls]
    have rem := ih (fun i hi => ok i (List.mem_append_right _ hi))
    have mev : marks (e::es) = e.mark.toList ++ marks es := by
      rw [marks,List.filterMap_cons];cases e.mark <;> rfl
    rw [middle,List.flatMap_cons,kids_append,← middle,head,rem,mev,List.flatMap_append]

theorem tape_kids (cs : List Call) (ok : ∀ t ∈ cuts S.events, kids (f t) = cs) :
    kids (S.tape f m b x) = scan m b x cs S.events := by
  rw [tape,kids_append,kids_append,middle_kids _ _ _ cs ok]
  simp only [kids,List.flatMap_singleton,scan,ends]

theorem middle_ticks (k : ℕ) (ok : ∀ t ∈ cuts es, ticks (f t) = k) :
    ticks (S.middle f m b es) = es.length + (cuts es).length*k := by
  induction es with
  | nil => simp [middle,cuts,ticks]
  | cons e es ih =>
    have eq : cuts (e::es) = (cut? e).toList ++ cuts es := by
      rw [cuts,List.filterMap_cons];cases cut? e <;> rfl
    rw [eq] at ok
    have cur : ticks (sub f e) = (cut? e).toList.length*k := by
      rw [sub]
      cases h : cut? e with
      | none => simp [ticks]
      | some t =>
        rw [Option.toList_some,List.length_singleton,Nat.one_mul]
        exact ok t (List.mem_append_left _ (by rw [h];exact List.mem_cons_self))
    have rem := ih (fun i hi => ok i (List.mem_append_right _ hi))
    rw [middle,List.flatMap_cons,ticks_append,← middle,rem,eq,List.length_cons,
      List.length_append,ticks,List.map_cons,List.sum_cons,← ticks,cur]
    ring

theorem tape_ticks (k : ℕ) (ok : ∀ t ∈ cuts S.events, ticks (f t) = k) :
    ticks (S.tape f m b x) = S.events.length + (cuts S.events).length*k + 2 := by
  rw [tape,ticks_append,ticks_append,middle_ticks _ _ _ k ok]
  simp [ticks]
  omega

end Stage
end Fourier.Staircase.Exchange.Budget
