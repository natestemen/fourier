import Fourier.SecondaryLayers

/-!
# Exchanging consecutive strings of bands

One job moves two lists as units. Its trace of single-band permutations
is used to prove location and transport identities. In the physical
implementation the whole job has one signed run program, including in
the case of a same-sign tie.
-/

namespace Fourier.Staircase.Exchange
open Secondary

structure Job where
  pre : List Slot
  xs : List Slot
  ys : List Slot
  left : Bool
  right : Bool

namespace Job

def shift (p : List Slot) (t : Job) : Job := { t with pre := p ++ t.pre }
def flip (t : Job) : Job := ⟨t.pre,t.ys,t.xs,t.right,t.left⟩
def moves (t : Job) := (cross t.xs t.ys).map (Move.shift t.pre)
def virtual (t : Job) : Bool := t.left == t.right

def target (t : Job) (p : Slot → Bool) (i : Slot) : Bool :=
  if i ∈ t.xs then t.left else if i ∈ t.ys then t.right else p i

end Job

def shift (p : List Slot) (js : List Job) := js.map (Job.shift p)
def back (js : List Job) := js.reverse.map Job.flip
def raw (js : List Job) := js.flatMap Job.moves
def exceptions (js : List Job) := js.filter Job.virtual

inductive Route : List Slot → List Job → List Slot → Prop where
  | nil (xs) : Route xs [] xs
  | cons {p x y r li ri js z} (rest : Route (p ++ y ++ x ++ r) js z) :
      Route (p ++ x ++ y ++ r) (⟨p,x,y,li,ri⟩ :: js) z

variable {a b c : List Slot} {js ks : List Job}

theorem Route.one (p x y r : List Slot) (l d : Bool) :
    Route (p ++ x ++ y ++ r) [⟨p,x,y,l,d⟩] (p ++ y ++ x ++ r) :=
  .cons (.nil _)

theorem Route.steps (u : Route a js b) : Trace a (raw js) b := by
  induction u with
  | nil => exact .nil _
  | @cons p x y r l d js z _ ih =>
    refine Trace.append ?_ ih
    simpa only [List.append_assoc] using (cross_trace x y).context p r

theorem Route.append (u : Route a js b) (v : Route b ks c) : Route a (js ++ ks) c := by
  induction u with
  | nil => exact v
  | cons _ ih => exact .cons (ih v)

theorem Route.before (u : Route a js b) (q : List Slot) :
    Route (q ++ a) (shift q js) (q ++ b) := by
  induction u with
  | nil => exact .nil _
  | @cons p x y r l d js z _ ih =>
    simpa only [shift,List.map_cons,Job.shift,List.append_assoc] using
      (Route.cons (p := q ++ p) (x := x) (y := y) (r := r) (li := l) (ri := d)
        (by simpa only [shift,List.append_assoc] using ih :
          Route (q ++ p ++ y ++ x ++ r) (shift q js) (q ++ z)))

theorem Route.after (u : Route a js b) (q : List Slot) : Route (a ++ q) js (b ++ q) := by
  induction u with
  | nil => exact .nil _
  | @cons p x y r l d js z _ ih =>
    simpa only [List.append_assoc] using
      (Route.cons (p := p) (x := x) (y := y) (r := r++q) (li := l) (ri := d)
        (by simpa only [List.append_assoc] using ih :
          Route (p ++ y ++ x ++ (r ++ q)) js (z ++ q)))

theorem Route.inverse (u : Route a js b) : Route b (back js) a := by
  induction u with
  | nil => exact .nil _
  | @cons p x y r l d js z _ ih =>
    rw [back,List.reverse_cons,List.map_append]
    exact ih.append (Route.one p y x r d l)

theorem raw_append (js ks : List Job) : raw (js ++ ks) = raw js ++ raw ks :=
  List.flatMap_append

theorem exceptions_append (js ks : List Job) :
    exceptions (js ++ ks) = exceptions js ++ exceptions ks := List.filter_append _ _

theorem exceptions_shift (p : List Slot) (js : List Job) :
    exceptions (shift p js) = shift p (exceptions js) := by
  induction js with
  | nil => rfl
  | cons j js ih =>
    unfold exceptions shift at *
    rw [List.map_cons,List.filter_cons,List.filter_cons]
    change (if j.virtual then _ else _) = _
    split <;> simp [ih]

theorem back_pure (h : exceptions js = []) : exceptions (back js) = [] := by
  rw [exceptions,List.filter_eq_nil_iff] at h ⊢
  intro t ht
  obtain ⟨j,hj,rfl⟩ := List.mem_map.mp ht
  have hh := h j (List.mem_reverse.mp hj)
  cases j with
  | mk p x y l d => cases l <;> cases d <;> simp [Job.virtual,Job.flip] at hh ⊢

end Fourier.Staircase.Exchange
