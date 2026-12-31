import Fourier.StaircaseSweepCache

/-!
# A sweep with one moving shape

The cache holds the middle shape immediately before and immediately
after a crossing. Only an edge operation moves its position. Starting
and ending at the public vertex recovers the original record type.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile
open CliffordT RectangleSchedule RectangleSchedule.Geometry

variable {b m N p t r q : ℕ} {g : Geometry}
    {a u f : Frontier} {c : Cell} {cs : List Cell}

structure Slot (V : Cache m) (S : Site b) (N p t : ℕ) where
  program : Circuit (Site.fullSize b m)
  action : S.geom.rank S.cols = Young.Cut.Panel.rowRank S.geom S.rows →
    S.todo.length ≤ bitReserve b → ∀ x : S.Input → ℂ,
      dist (eval program (V.record b (vertex S.rows S.cell) x))
        (V.record b (vertex S.rows S.cell) (S.crossing.layer x)) ≤
        tol (allocation N p t b).r * amplitudeNorm x

structure Grid (V : Cache m) (b N p t : ℕ) (signs : g.Opposite r q) where
  cap : g.rank q ≤ b
  balance : g.rank q = Young.Cut.Panel.rowRank g r
  room : r*q ≤ bitReserve b
  edge : EdgeWord V b r q g
  cell : ∀ {a f c cs} (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    Slot V (Site.mk g r q signs a f c cs av adj cap) N p t

namespace Grid
variable {V : Cache m} {signs : g.Opposite r q} (D : Grid V b N p t signs)

def Bounded (H L : ℕ) : Prop := D.edge.Bounded H ∧
  ∀ {a f c cs} (av : Ready r q a (c::cs)) (adj : Adjacent r c a f),
    (D.cell av adj).program.length ≤ L

theorem within (av : Ready r q a (c::cs)) : vertex r c ≤ r+q := by
  have := av.fresh
  unfold vertex
  omega

def words : {a f : Frontier} → {cs : List Cell} →
    Path r q a cs f → Ready r q a cs → ℕ → Circuit (Site.fullSize b m)
  | _,_,_,.nil _,av,i => D.edge.move av i 0
  | _,_,_,.cons (c := c) av adj tail,_,i =>
    D.edge.move av i (vertex r c) ++ (D.cell av adj).program ++
      words tail (av.advance adj) (vertex r c)

def executed := D.words (schedule r q) (ready_initial r q) 0

theorem cost {H L : ℕ} (paid : D.Bounded H L) (path : Path r q a cs f)
    (av : Ready r q a cs) (i : ℕ) (hi : i ≤ r+q) :
    (D.words path av i).length ≤ travel r i cs * H + cs.length * L := by
  induction path generalizing i with
  | nil =>
    simpa [words,travel] using D.edge.price av paid.1 i 0 hi (Nat.zero_le _)
  | @cons a u f c cs h adj tail ih =>
    rw [words,List.length_append,List.length_append,travel,List.length_cons,Nat.add_mul,Nat.succ_mul]
    have h₁ := D.edge.price h paid.1 i (vertex r c) hi (within h)
    have h₂ := paid.2 h adj
    have h₃ := ih (h.advance adj) (vertex r c) (within h)
    omega

theorem gate_bound {H L : ℕ} (paid : D.Bounded H L) :
    D.executed.length ≤ r*q*(L+2*H) := by
  have h := D.cost paid (schedule r q) (ready_initial r q) 0 (Nat.zero_le _)
  rw [round_trip,cell_count] at h
  exact h.trans_eq (by ring)

end Grid
end Fourier.Staircase.Sweep.Mobile
