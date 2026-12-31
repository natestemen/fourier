import Fourier.StaircaseStripBoxTable
import Fourier.StaircaseStripImages

/-!
# A compact strip to ordinary tableau circuit

First emit a signed word on a public set of slots. On those same
slots replace the signed letters by ordinary boxes. The resulting
unitary has no signed word left over. Its error is entirely due to
the first stage.
-/

noncomputable section
namespace Fourier.Staircase.Peel.Box
open Contents CliffordT CliffordT.Synthesis Strip Young FiniteExterior

structure Case (a : Plan) (z b r o : ℕ) {l h : ℕ} (f : Fin l ↪ Fin h)
    extends Entry a r z o f where
  small : hi.val.card ≤ b
  pairs : Lane.Fields h b
  blank : ∀ i, pairs (f i) = fun _ => false

namespace Bridge
variable {a : Plan} {z b r o l h : ℕ} {f : Fin l ↪ Fin h}

abbrev extra (a : Plan) (z b r h : ℕ) := Lane.extra a (Table.bits z r (a.d+1)) h b
abbrev wires (a : Plan) (z b r h : ℕ) := Tape.wires a (extra a z b r h) r h

def post (z : ℕ) (r : ℕ) (f : Fin l ↪ Fin h) (le : sizeBits b ≤ a.d+1) :
    Circuit (wires a z b r h) :=
  Lane.script (Table.refs z r (a.d+1)) (Table.mode z r (a.d+1) 1) le f

def circuit (z : ℕ) (f : Fin l ↪ Fin h) (le : sizeBits b ≤ a.d+1) (spare : r < a.K)
    (K : Routine) :=
  Tape.circuit a (extra a z b r h) r K spare.le f ++ post z r f le

def ideal (z : ℕ) (f : Fin l ↪ Fin h) (le : sizeBits b ≤ a.d+1) (spare : r < a.K) :=
  (Tape.ideal a (extra a z b r h) r spare.le f).trans (eval (post z r f le))

theorem accuracy (z : ℕ) (f : Fin l ↪ Fin h) (le : sizeBits b ≤ a.d+1) (spare : r < a.K)
    (K : Routine) : Switch.Close (circuit z f le spare K) (ideal z f le spare) (l*tol a.r) := by
  intro ψ
  rw [circuit,eval_append,ideal,LinearIsometryEquiv.trans_apply,(eval _).isometry.dist_eq]
  exact Tape.accuracy _ _ _ _ _ _ ψ

variable (X : Case a z b r o f) (spare : r < a.K)

def data := Table.data X.hi.val X.mode a.d o r X.bits

def start (spare : r < a.K) : State (wires a z b r h) :=
  Tape.frame (X.toEntry.stock spare) (Lane.panel a (data X) X.pairs) X.mode X.tape

def finish (spare : r < a.K) : State (wires a z b r h) :=
  ∑ U : Tableau X.hi, (StripSeed.vector X.valid X.len X.base U : ℂ) •
    Tape.frame (X.toEntry.stock spare).exhausted
      (Lane.panel a (data X) (Lane.fill f X.len X.bound X.pairs U)) X.mode X.tape

theorem tableau (le : sizeBits b ≤ a.d+1) (K : Routine) :
    ideal z f le spare (start X spare) = finish X spare := by
  rw [ideal,LinearIsometryEquiv.trans_apply,start,Entry.stock,
    Diagram.tableau X.valid X.len X.base o _ _ X.offset spare X.fits X.room f X.bound X.free K,
    Diagram.expanded,map_sum,finish]
  refine Finset.sum_congr rfl fun U _ => ?_
  rw [map_smul]
  by_cases nz : StripSeed.vector X.valid X.len X.base U = 0
  · simp only [nz,Complex.ofReal_zero,zero_smul]
  apply congrArg (_ • ·)
  exact Lane.done _ _ le f X.len X.bound X.valid o _ (data X) X.tape X.pairs
    (Table.ready _ _ _ _ _ _ X.fits) (Table.oriented _ _ _ _) X.room
    X.offset X.fits X.small X.free X.blank (StripSeed.vector_prefix _ _ _ _ nz)

theorem compression (le : sizeBits b ≤ a.d+1) (K : Routine) :
    (ideal z f le spare).symm (finish X spare) = start X spare := by
  rw [← tableau X spare le K,LinearIsometryEquiv.symm_apply_apply]

end Bridge
end Fourier.Staircase.Peel.Box
