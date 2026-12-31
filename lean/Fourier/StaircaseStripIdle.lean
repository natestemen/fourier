import Fourier.StaircaseStripZero
import Fourier.StaircaseStripSentinel
import Fourier.StaircaseStripCollect

/-!
# Padded calls on an exhausted strip

Both signs and the in-place update are neutral on the reserved blank
letter. This matters when the number of remaining boxes is coherent.
-/

noncomputable section
namespace Fourier.Staircase.Peel
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare CliffordT.Synthesis
open FiniteExterior Strip

namespace Sign.Bus
variable {n d r u : ℕ} (P : Bus n r d)

theorem idle (room : Sign.Ports.size d ≤ u) (x : Bits n)
    (hz : x P.z = false) (empty : ∀ j, x (P.lo j) = x (P.hi j 0))
    (blank : x (P.next (Fin.last d)) = false) :
    eval (P.circuit room) (Digit.ket u x false) = Digit.ket u x false := by
  have step (j : Fin r) : eval ((P.probe j).test.word (q := n+u+1) (by omega))
      (Digit.ket u x false) = (1:ℂ) • Digit.ket u x false := by
    rw [apply_one,(P.probe j).readout x hz]
    simp [probe,empty,Particle.sign]
  rw [circuit,eval_append,diagonal _ _ _ step,Finset.prod_const_one,one_smul,apply_one,P.mode]
  simp [blank,Particle.sign]

end Sign.Bus

namespace Stock
variable {a : Plan} {r : ℕ} (D : Stock a r)

def Safe := ∀ j, D.lines.lo j+1 < 2^a.d

theorem safe_drop (i : D.lines.Active) (h : D.Safe) : (D.drop i).Safe := h

theorem done : IsEmpty D.exhausted.lines.Active := ⟨fun i => (lt_irrefl _) i.property⟩

end Stock

namespace Shift
variable {a : Plan} {r b u : ℕ} (m : ℕ) (D : Stock a r) (p : Bits b)
    (s : Orientation)

theorem idle (h : room r a.d u) (small : D.Safe) :
    eval (circuit m b r a.d h)
      (Digit.ket u (state m D.exhausted p s (fun _ => false)) false) =
      Digit.ket u (state m D.exhausted p s (fun _ => false)) false := by
  let x := state m D.exhausted p s (fun _ => false)
  let P := bus m b r a.d
  have zero : x P.z = false := (previous m D.exhausted p s _ _).trans
    (Record.at_mode D.exhausted p s 0)
  have src : value (x ∘ P.next) = 0 := by
    have eq : x ∘ P.next = Digit.binary (a.d+1) 0 := by
      rw [Pack.zero]
      exact funext fun l => Fin.append_right (Fin.append (Record.bits D.exhausted p s)
        (fun _ : Fin m => false)) (fun _ : Fin (a.d+1) => false) l
    rw [eq,Digit.binary_value _ _ (by positivity)]
  have at_hi (j : Fin r) : value (x ∘ P.hi j) = D.lines.lo j + 2^a.d :=
    (congrArg value (read_hi m D.exhausted p s (fun _ => false) j)).trans
      (Stock.val (D.lower_lt j))
  have lo (j : Fin r) : 0 < value (x ∘ P.hi j) := by rw [at_hi]; positivity
  have hi (j : Fin r) : value (x ∘ P.hi j)+1 < 2^(a.d+1) := by
    rw [at_hi,pow_succ]
    have := small j
    omega
  exact Mutation.apply _ x x (Mutation.blank _) (fun _ _ => rfl)
    (fun _ => by simp [Mutation.blank]) _ _ _ (Adjust.inactive P x zero src lo hi false)
      (Adjust.inactive P x zero src lo hi true)

end Shift

namespace Signed
variable {a : Plan} {b r : ℕ} (D : Stock a r) (p : Bits b) (s : Orientation)

theorem quiet :
    eval (phase a b r) (live D.exhausted p s (fun _ => false)) =
      live D.exhausted p s (fun _ => false) := by
  let x := input D.exhausted p s (fun _ => false)
  apply (bus a b r).idle (Sign.enough a) x
  · exact (original D.exhausted p s (fun _ => false) (Record.modeWire b r a.d 0)).trans
      (Record.at_mode D.exhausted p s 0)
  · intro j
    have l := original D.exhausted p s (fun _ => false) (Record.lo b r a.d j 0)
    have h := original D.exhausted p s (fun _ => false) (Record.hi b r a.d j 0)
    exact (l.trans (congrFun (Record.at_lo D.exhausted p s j) 0)).trans
      (h.trans (congrFun (Record.at_hi D.exhausted p s j) 0)).symm
  · exact Fin.append_right (Fin.append (Record.bits D.exhausted p s) D.exhausted.start)
      (fun _ : Fin (plan a).d => false) (Fin.last a.d)

theorem idle (K : Routine) :
    ideal a b r (live D.exhausted p s (fun _ => false)) =
      live D.exhausted p s (fun _ => false) := by
  have e := Device.idle (Record.decode a b r) D.exhausted (Record.bits D.exhausted p s)
    K (Record.name _ _ _) D.done
  rw [ideal,LinearIsometryEquiv.trans_apply,live,e]
  exact quiet D p s

end Signed

namespace Step
variable {a : Plan} {b r : ℕ} (D : Stock a r) (p : Bits b) (s : Orientation)

theorem idle (K : Routine) (ok : r ≤ a.K) (safe : D.Safe) :
    ideal a b r ok (Pack.clean D.exhausted p s (fun _ => false)) =
      Pack.clean D.exhausted p s (fun _ => false) := by
  rw [ideal,reference,LinearIsometryEquiv.trans_apply,LinearIsometryEquiv.trans_apply,
    LinearIsometryEquiv.trans_apply,Pack.load,Signed.idle _ _ _ K,erase]
  exact Shift.idle (Device.extent a) D p s (room a r ok) safe

end Step
end Fourier.Staircase.Peel
