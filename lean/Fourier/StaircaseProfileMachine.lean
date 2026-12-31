import Fourier.StaircaseProfilePrefix

/-!
# Running the addressed mixed machine with endpoint scratch attached
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open CliffordT RectangleSchedule Particle.Tagged Profile

variable {b N p t m r q : ℕ} {small : b ≤ 2*N}
    {fit : data (allocation N p t b) ≤ m}

def Site.Instruction.widen {S : Site b} (G : S.Instruction small fit) (extra : ℕ) :
    S.Instruction small (fit.trans (Nat.le_add_left m extra)) where
  word := Prefix.lift (Prefix.size b m extra) G.word
  error bal enough x := by
    rw [← Prefix.encoded b m extra,← Prefix.encoded b m extra (S.crossing.layer x),
      Prefix.run,LinearIsometry.dist_map]
    exact G.error bal enough x

namespace Machine
variable {g : Geometry} {signs : g.Opposite r q} (D : Machine signs small fit) (extra : ℕ)

def widen : Machine signs small (fit.trans (Nat.le_add_left m extra)) where
  cap := D.cap
  balance := D.balance
  room := D.room
  slot av adj := (D.slot av adj).widen extra

theorem bound_widen {L : ℕ} (h : D.Bounded L) : (D.widen extra).Bounded L := by
  intro a f c cs av adj
  exact (Prefix.length (Prefix.size b m extra) (D.slot av adj).word).trans_le (h av adj)

theorem widen_words {a f : Frontier} {cs : List Cell} (u : Path r q a cs f) :
    (D.widen extra).words u = Prefix.lift (Prefix.size b m extra) (D.words u) := by
  induction u with
  | nil => rfl
  | cons av adj tail ih =>
    rw [words,words,ih,Prefix.lift,Prefix.lift,place_append]
    rfl

theorem widen_cost : (D.widen extra).executed.length = D.executed.length := by
  rw [executed,widen_words,Prefix.length]
  rfl

end Machine
end Fourier.Staircase.Sweep
