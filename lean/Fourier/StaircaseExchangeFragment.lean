import Fourier.StaircaseExchangePrecision
import Fourier.StaircaseAssembly

/-!
# Literal local fragments with holes for recursive requests

A fragment keeps the emitted Clifford word as an index. Recursive
requests contribute no local word, so equality with the tape is
literal even when a batch interleaves preparation, children and
erasure. A tape run is checked piece by piece with matching images
and machine states.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.Budget
open CliffordT

variable {N q p r t w k j : ℕ} {P : Machine.Program} {req : Requests N q}
    {a b z : Point N q} {cs : List Call} {gs : Circuit q} {xs : Tape q}

/-- Indices following the endpoints are child occurrences, local word,
approximation slots, generation time, and child peak. -/
inductive Fragment (P : Machine.Program) (req : Requests N q) (p r : ℕ) :
    Point N q → Point N q → List Call → Circuit q → ℕ → ℕ → ℕ → Prop where
  | skip (a) : Fragment P req p r a a [] [] 0 0 0
  | localOp {a b : Point N q} {time slots : ℕ}
      (job : CliffordT.Slot a.view b.view)
      (run : Machine.Run P a.pc b.pc (job.word.map Machine.token) time)
      (ok : job.error ≤ (slots:ℝ)*tol (localBits N p r)) :
      Fragment P req p r a b [] job.word slots time 0
  | child {a b : Point N q} {c : Call} {w : ℕ} (need : req c a b w) :
      Fragment P req p r a b [c] [] 0 0 w
  | join {a b z : Point N q} {cs ds : List Call} {gs hs : Circuit q}
      {slots time peak extra ticks reserve : ℕ}
      (first : Fragment P req p r a b cs gs slots time peak)
      (last : Fragment P req p r b z ds hs extra ticks reserve) :
      Fragment P req p r a z (cs ++ ds) (gs ++ hs) (slots+extra) (time+ticks) (max peak reserve)

theorem Fragment.body (h : Fragment P req p r a b cs gs k t w) :
    Body P req p r a b cs gs.length t k w := by
  induction h with
  | skip a => exact .done _
  | localOp job run ok => simpa using Body.piece job run ok (Body.done (spec := req) _)
  | child need => simpa using Body.invoke need (Body.done (P := P) (p := p) (r := r) _)
  | join _ _ ih jh => rw [List.length_append];exact ih.append jh

inductive Runs (P : Machine.Program) (req : Requests N q) (p r : ℕ) :
    Point N q → Point N q → Tape q → ℕ → ℕ → Prop where
  | done (a) : Runs P req p r a a [] 0 0
  | cons {a b z : Point N q} {head : Piece q} {tail : Tape q} {t k v w : ℕ}
      (first : Fragment P req p r a b head.kids head.word head.ticks t v)
      (last : Runs P req p r b z tail k w) :
      Runs P req p r a z (head::tail) (t+k) (max v w)

theorem Runs.body (h : Runs P req p r a b xs t w) :
    Body P req p r a b (kids xs) (words xs).length t (ticks xs) w := by
  induction h with
  | done a => exact .done _
  | cons first _ ih =>
    rw [kids,List.flatMap_cons,words,List.flatMap_cons,List.length_append,ticks,List.map_cons,
      List.sum_cons]
    exact first.body.append ih

theorem Runs.append {ys : Tape q} (h : Runs P req p r a b xs t w)
    (i : Runs P req p r b z ys k j) :
    Runs P req p r a z (xs ++ ys) (t+k) (max w j) := by
  induction h with
  | done => simpa using i
  | cons first _ ih =>
    rw [List.cons_append,Nat.add_assoc,max_assoc]
    exact .cons first (ih i)

end Fourier.Staircase.Exchange.Budget
