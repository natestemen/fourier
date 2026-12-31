import Fourier.StaircaseMeetingIntervals
import Fourier.StaircaseProfileWire

/-!
# A reusable bank for the moving vertex

Each move receives the two signed charges of the current strip. A
fixed permutation returns the new diagram to the first slot, keeping
both charges in place. Therefore one reversed call works for a
downward edge and one charge loader suffices on both sides.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT CliffordT.Reversible Exterior.Batch Port
open Cauchy.Cuts.Runs Cauchy.Cuts.Runs.Move Young.StripSeed Strip

variable {d r k : ℕ}

private def flip (d r : ℕ) : Fin (d+r+(d+r)) → Fin (d+r+(d+r)) :=
  Fin.addCases
    (Fin.addCases (fun i => Fin.natAdd (d+r) (i.castAdd r))
      (fun j => (Fin.natAdd d j).castAdd (d+r)))
    (Fin.addCases (fun i => (i.castAdd r).castAdd (d+r))
      (fun j => Fin.natAdd (d+r) (Fin.natAdd d j)))

private theorem involutive (d r : ℕ) : Function.Involutive (flip d r) := by
  intro i
  cases i using Fin.addCases <;> rename_i j <;> cases j using Fin.addCases <;>
    simp only [flip,Fin.addCases_left,Fin.addCases_right]

private theorem reorder_exists (d r : ℕ) :
    ∃ C : Circuit (d+r+(d+r)), C.length ≤ 3*(d+r+(d+r)) ∧
      ∀ (x y : Bits d) (u v : Bits r),
        eval C (ket (Fin.append (Fin.append x u) (Fin.append y v))) =
          ket (Fin.append (Fin.append y u) (Fin.append x v)) := by
  obtain ⟨gs,π,price,act,perm⟩ := Profile.Wire.move
    ⟨flip d r,(involutive d r).injective⟩ (Function.Embedding.refl _)
  refine ⟨lower gs,(bill_eq_length _).symm.trans_le price,fun x y u v => ?_⟩
  rw [ket,eval_lower_basis,act]
  apply congrArg (EuclideanSpace.basisFun _ ℂ)
  funext i
  have e : π i = flip d r i := perm i
  rw [Function.comp_apply,e]
  cases i using Fin.addCases <;> rename_i j <;> cases j using Fin.addCases <;>
    simp only [flip,Fin.addCases_left,Fin.addCases_right,Fin.append_left,Fin.append_right]

def reorder (d r k : ℕ) : Circuit (HandOff.width d r k) :=
  place (Cauchy.Control.front _ k) (reorder_exists d r).choose

theorem reorder_at (x y : Bits d) (u v : Bits r) :
    eval (reorder d r k)
        (ket (HandOff.pair (d := d) (r := r) k (Fin.append x u) (Fin.append y v))) =
      ket (HandOff.pair (d := d) (r := r) k (Fin.append y u) (Fin.append x v)) :=
  Phase.side _ _ _ _ ((reorder_exists d r).choose_spec.2 x y u v)

variable (a : FiniteExterior.Plan) (hd : 0 < a.d)

/-- The two phase fields contain only signed counts of changed boxes.
The second shape slot and the entire sort history are blank. -/
def loaded (x : Bits (one a)) (n : ℕ) (F : Edges a) :=
  HandOff.pair (d := one a) (r := one (patch a)) (Cauchy.Cuts.Runs.Move.space a)
    (Fin.append x (phase a n (changes a F false)))
    (Fin.append (fun _ => false) (phase a ((2^a.d-(n%2^a.d))%2^a.d) (changes a F true)))

def up : Circuit (HandOff.count a) :=
  HandOff.pass a hd ++ reorder (one a) (one (patch a)) _

theorem cost :
    (up a hd).length ≤ 43000*a.K*a.D^3 := by
  obtain ⟨w,p⟩ := HandOff.price a hd
  rw [up,List.length_append,reorder,place_length]
  have h := (reorder_exists (one a) (one (patch a))).choose_spec.1
  unfold HandOff.count HandOff.width at w
  linarith only [p,h,w,Nat.zero_le (Cauchy.Cuts.Runs.Move.space a),Nat.zero_le (a.K*a.D^3)]

variable {a} {D E : YoungDiagram} {A B : ListAt a} {s : Orientation} {b : ℕ}

set_option maxHeartbeats 1300000 in
theorem shift (ha : Normal D A) (hb : Normal E B) (v : Valid s D E) (cap : E.card ≤ b)
    (room : Nat.sqrt (2*E.card) ≤ a.K-1) (bits : b < 2^a.d) :
    let C := E.cells \ D.cells
    let F := intervals a b s C
    eval (up a hd) (ket (loaded a (code a D A) C.card F)) =
      ket (loaded a (code a E B) C.card F) := by
  intro C F
  have g : Grows a D E F := from_changes v cap (room.trans (Nat.sub_le _ _)) bits
  have h := HandOff.move hd ha hb g (cap.trans_lt bits) room
  have eq : C.card = E.card-D.card :=
    Finset.card_sdiff_of_subset (YoungDiagram.cells_subset_iff.mpr v.le)
  rw [up,eval_append,eq]
  exact Eq.trans (congrArg (eval _) h) (reorder_at _ _ _ _)

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
