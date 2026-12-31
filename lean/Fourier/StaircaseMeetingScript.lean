import Fourier.StaircaseMeetingJourney

/-!
# A single public moving sweep over all exterior sectors

The emitter has no argument for a cut geometry. Its only inputs are
the public shelf, the dimensions, a processor word and a local pair
of conversions for every public operand. Named edges stay in place.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry Port Exterior.Batch
open Exchange.OpenRun

variable {r q b N p t m : ℕ} {g : Geometry}
    {a f : Frontier} {c : Cell} {cs : List Cell}
    {R : Shelf (allocation N p t b) b r q}

structure Script (m : ℕ) (R : Shelf (allocation N p t b) b r q) where
  fit : HandOff.count (allocation N p t b) ≤ m
  room : r*q ≤ bitReserve b
  pair : ∀ w : Window (b := b) r q, Pair m R w

namespace Script
variable (D : Script m R) (U : Circuit m)

include D in
theorem enough (av : Ready r q a (c :: cs)) : cs.length < bitReserve b := by
  obtain ⟨done,h,_⟩ := av
  have e := congrArg List.length h
  rw [List.length_append,List.length_cons,cell_count] at e
  have := D.room
  omega

def request (av : Ready r q a (c::cs)) : Window (b := b) r q :=
  let hit := av.fresh
  ⟨c,⟨_,D.enough av⟩,
   by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols,hit.1],
   by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols,hit.2.1]⟩

def words : {a f : Frontier} → {cs : List Cell} →
    Path r q a cs f → Ready r q a cs → ℕ → Circuit (m+R.width)
  | _,_,_,.nil _,av,i => R.travel D.fit av i 0
  | _,_,_,.cons (c := c) av adj tail,_,i =>
    R.travel D.fit av i (vertex r c) ++ (D.pair (D.request av)).run U ++
      words tail (av.advance adj) (vertex r c)

def executed := D.words U (schedule r q) (ready_initial r q) 0

def Priced (L : ℕ) : Prop := ∀ w, (D.pair w).cost ≤ L

theorem cost {L : ℕ} (paid : D.Priced L) (path : Path r q a cs f)
    (av : Ready r q a cs) (i : ℕ) :
    (D.words U path av i).length ≤
      travel r i cs * moveCost N p t b + cs.length * (L+U.length) := by
  induction path generalizing i with
  | nil => simpa [words,travel] using R.travel_cost D.fit av i 0
  | @cons a u f c cs h adj tail ih =>
    rw [words,List.length_append,List.length_append,travel,List.length_cons,Nat.add_mul,Nat.succ_mul,
      Pair.price]
    have h₁ := R.travel_cost D.fit h i (vertex r c)
    have h₂ := paid (D.request h)
    have h₃ := ih (h.advance adj) (vertex r c)
    omega

theorem gates {L : ℕ} (paid : D.Priced L) :
    (D.executed U).length ≤ r*q*(L+U.length+2*moveCost N p t b) := by
  have h := D.cost U paid (schedule r q) (ready_initial r q) 0
  rw [round_trip,cell_count] at h
  exact h.trans_eq (by ring)

variable (T : Lists.Format N p t b)
    {P : Processor b N p t m} (B : Alphabet P) (signs : g.Opposite r q)

structure Valid : Prop where
  covers : R.Fits g
  localWord : ∀ {a f c cs} (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    Local (Site.mk g r q signs a f c cs av adj covers.limit) R (D.enough av)
      D.fit T B (D.pair (D.request av))

variable {D T B signs} (V : D.Valid T B signs) (small : b ≤ 2*N) (normal : Lists.Canonical T)

include V small normal in
theorem Valid.error (path : Path r q a cs f) (av : Ready r q a cs)
    (i : ℕ) (hi : i ≤ r+q) (x : g.Cut a cs → ℂ) :
    dist (eval (D.words P.word path av i) (R.vector D.fit T i x))
      (R.vector D.fit T 0 (Machine.action signs path x)) ≤
        (cs.length:ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  induction path generalizing i with
  | nil =>
    rw [words,R.transport D.fit av T small normal V.covers i 0 hi (Nat.zero_le _)]
    simp [Machine.action,Path.product]
  | @cons a u f c cs h adj tail ih =>
    let y := (splits signs h adj).layer x
    let j := vertex r c
    let G := D.words P.word tail (h.advance adj) j
    rw [words,eval_append,eval_append,R.transport D.fit h T small normal V.covers i _ hi
      (Grid.within h),Machine.next,List.length_cons]
    have mass : amplitudeNorm y = amplitudeNorm x :=
      Site.preserves (S := ⟨g,r,q,signs,a,u,c,cs,h,adj,V.covers.limit⟩) x
    have first := (V.localWord h adj).act small normal V.covers x
    have rest := ih (h.advance adj) j (Grid.within h) y
    rw [mass] at rest
    refine (dist_triangle _ (eval G (R.vector D.fit T j y)) _).trans ?_
    rw [Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm,
      show ∀ z w, dist (eval G z) (eval G w) = dist z w from (eval G).isometry.dist_eq]
    exact add_le_add rest first

include V small normal in
theorem Valid.rectangle (x : g.OpenInput r q → ℂ) :
    dist (eval (D.executed P.word) (R.vector D.fit T 0 x))
      (R.vector D.fit T 0 (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  have h := V.error small normal (schedule r q) (ready_initial r q) 0 (Nat.zero_le _) x
  rw [cell_count] at h
  exact h

end Script
end Fourier.Staircase.Sweep.Mobile.MeetingEdge
