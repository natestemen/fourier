import Fourier.StaircaseSweepHybrid

/-!
# Execution along the public rectangular path

No condition is imposed on the action off the legal cuts. The unitary
on the full bit register carries previous errors without increasing
them. Only the ideal vector at each crossing needs the slot theorem.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry CliffordT Particle.Tagged

variable {b N p t m r q : ℕ} {g : Geometry}

/-- The public recursion consumes a gate list with an estimate on
the recorded input. Both the abstract launch description and the
literal parallel walk can produce such a list. -/
structure Site.Instruction (S : Site b) (_small : b ≤ 2*N)
    (_fit : data (allocation N p t b) ≤ m) where
  word : Circuit (Site.fullSize b m)
  error : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows →
    S.todo.length ≤ bitReserve b → ∀ x : S.Input → ℂ,
      dist (eval word (recorded b m x)) (recorded b m (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * amplitudeNorm x

def Site.Slot.instruction {S : Site b} {small : b ≤ 2*N}
    {fit : data (allocation N p t b) ≤ m} (G : S.Slot small fit) :
    S.Instruction small fit := ⟨G.word,G.error⟩

structure Machine (signs : g.Opposite r q) (small : b ≤ 2*N)
    (fit : data (allocation N p t b) ≤ m) where
  cap : g.rank q ≤ b
  balance : g.rank q = Young.Cut.Panel.rowRank g r
  room : r*q ≤ bitReserve b
  slot : ∀ {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (Site.mk g r q signs a f c cs av adj cap).Instruction small fit

namespace Machine

variable {signs : g.Opposite r q} {small : b ≤ 2*N}
    {fit : data (allocation N p t b) ≤ m} (D : Machine signs small fit)
    {a f u : Frontier} {c : Cell} {cs : List Cell}

theorem enough (D : Machine signs small fit) (av : Ready r q a (c::cs)) :
    cs.length ≤ bitReserve b := by
  obtain ⟨done,h,_⟩ := av
  have e := congrArg List.length h
  rw [List.length_append,List.length_cons,cell_count] at e
  have h := D.room
  omega

def words : {a : Frontier} → {cs : List Cell} → {f : Frontier} →
    Path r q a cs f → Circuit (Site.fullSize b m)
  | _,_,_,.nil _ => []
  | _,_,_,.cons av adj tail => (D.slot av adj).word ++ words tail

def executed := D.words (schedule r q)

def Bounded (L : ℕ) := ∀ {a f : Frontier} {c : Cell} {cs : List Cell}
    (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (D.slot av adj).word.length ≤ L

theorem cost {L : ℕ} (h : D.Bounded L) (path : Path r q a cs f) :
    (D.words path).length ≤ cs.length * L := by
  induction path with
  | nil => simp [words]
  | cons av adj tail ih =>
    rw [words,List.length_append,List.length_cons,Nat.succ_mul,Nat.add_comm]
    exact Nat.add_le_add ih (h av adj)

theorem gate_bound {L : ℕ} (h : D.Bounded L) :
    D.executed.length ≤ r*q*L := by
  simpa only [executed,cell_count] using D.cost h (schedule r q)

def action (signs : g.Opposite r q) (path : Path r q a cs f) :=
  path.product (compressed (splits signs))

theorem next (av : Ready r q a (c::cs)) (adj : Adjacent r c a f) (tail : Path r q f cs u)
    (x : g.Cut a (c::cs) → ℂ) :
    action signs (.cons av adj tail) x =
      action signs tail ((splits signs av adj).layer x) := rfl

theorem first (av : Ready r q a (c::cs)) (adj : Adjacent r c a f)
    (x : g.Cut a (c::cs) → ℂ) :
    dist (eval (D.slot av adj).word (recorded b m x))
      (recorded b m ((splits signs av adj).layer x)) ≤
        tol (allocation N p t b).r * amplitudeNorm x :=
  (D.slot av adj).error D.balance (D.enough av) x

theorem norm_next (D : Machine signs small fit) (av : Ready r q a (c::cs))
    (adj : Adjacent r c a f) (x : g.Cut a (c::cs) → ℂ) :
    amplitudeNorm ((splits signs av adj).layer x) = amplitudeNorm x :=
  Site.preserves (S := ⟨g,r,q,signs,a,f,c,cs,av,adj,D.cap⟩) x

private theorem accum {k : ℕ} (U : Circuit k) (x y z : State k)
    {e : ℝ} (n : ℕ) (one : dist x y ≤ e)
    (rest : dist (eval U y) z ≤ (n:ℝ) * e) :
    dist (eval U x) z ≤ ((n+1:ℕ):ℝ)*e := by
  refine (dist_triangle _ (eval U y) _).trans ?_
  rw [(eval U).isometry.dist_eq,Nat.cast_add,Nat.cast_one,add_mul,one_mul,add_comm]
  exact add_le_add rest one

theorem error (path : Path r q a cs f) (x : g.Cut a cs → ℂ) :
    dist (eval (D.words path) (recorded b m x)) (recorded b m (action signs path x)) ≤
      (cs.length:ℝ) * (tol (allocation N p t b).r * amplitudeNorm x) := by
  induction path with
  | nil => simp [words,action,Path.product]
  | cons av adj tail ih =>
    rw [words,eval_append,next,List.length_cons]
    refine accum _ _ _ _ _ (D.first av adj x) ?_
    have h := ih ((splits signs av adj).layer x)
    rw [D.norm_next av adj x] at h
    exact h

theorem rectangle (x : g.OpenInput r q → ℂ) :
    dist (eval D.executed (recorded b m x)) (recorded b m (Geometry.rectangle signs x)) ≤
      ((r*q:ℕ):ℝ)*(tol (allocation N p t b).r * amplitudeNorm x) := by
  have h := D.error (schedule r q) x
  rw [cell_count] at h
  exact h

end Machine
end Fourier.Staircase.Sweep
