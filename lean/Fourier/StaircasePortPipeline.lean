import Fourier.StaircasePortReblock

/-!
# Prepare, run and erase both local records

The geometry consumes the common row profile. The parity calculation
uses the profile and geometry together. The processor sees both records
and a clean workspace. The distance statement is on the full state,
so it charges residual garbage after the inverse oracle.
-/

noncomputable section
namespace Fourier.Staircase.Port.Join
open CliffordT CliffordT.Boolean Cauchy Cauchy.Compact Exterior.Batch

variable {n q r t s : ℕ} (A : Job n r) (B : Job (r+n) t) (s : ℕ) (pin : Fin n)

def job := zeros (joint A B) s pin

theorem ready (x : Bits n) (u : Bits r) (v : Bits t)
    (f : A.program.answer A.output x = u) (g : B.program.answer B.output (Fin.append u x) = v) :
    (job A B s pin).program.answer (job A B s pin).output x =
      Fin.append (Fin.append u v) (fun _ => false) := by
  change answer (zeros _ _ _) _ = _
  rw [zeros_answer,joint_answer,show answer A x = u from f,show answer B _ = v from g]

variable (q : ℕ)

abbrev width := q+(r+t+s) + (job A B s pin).size + n

def bulk (x : Bits n) : State q →ₗᵢ[ℂ] State (q+(r+t+s) + (job A B s pin).size + n) :=
  Place.free q (r+t+s) (job A B s pin).size x

def gate (G : Circuit (q+r+t+s)) : Circuit (q+(r+t+s) + (job A B s pin).size + n) :=
  Place.wrap q (job A B s pin) (transport (assoc q r t s) G)

theorem budget (G : Circuit (q+r+t+s)) :
    (gate A B s pin q G).length ≤ G.length + 2*(30*(A.size+B.size+1)+(r+t+s)) := by
  apply (Place.length q (job A B s pin) (transport (assoc q r t s) G)).trans
  rw [length]
  exact le_rfl

theorem column (x : Bits n) (z : Bits q) :
    bulk A B s pin q x (ket z) =
      ket (Fin.append (Source.pad (Place.room q (r+t+s) (job A B s pin).size) z) x) :=
  Place.free_basis _ _ _ _

theorem run (x : Bits n) (u : Bits r) (v : Bits t)
    (f : A.program.answer A.output x = u) (g : B.program.answer B.output (Fin.append u x) = v)
    (G : Circuit (q+r+t+s)) (z w : State q) :
    dist (eval (gate A B s pin q G) (bulk A B s pin q x z)) (bulk A B s pin q x w) =
      dist (eval G (attach u v s z)) (attach u v s w) := by
  unfold gate bulk
  rw [Place.distance,ready A B s pin x u v f g,← moved,← moved,distance]

end Fourier.Staircase.Port.Join
