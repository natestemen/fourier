import Fourier.StaircaseExchangeBlock

/-!
# One synchronized ordinary event

A fixed word covers vertical-first and horizontal-first encounters,
inactive controls and padding. Only the input and output relabelings
need know the orientation. Equal geometries and unequal degrees are
allowed inside one coherent superposition.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Contents Exterior DiagramWindow.Ribbon FiniteExterior Staircase.Cauchy

variable {N p t r k : ℕ} {a : Plan} (L : Synthesis.Routine)

inductive Meeting (a : Plan) : State (dualSize a) → State (dualSize a) → Prop
  | vertical {m h k v N : ℕ} {K : Shape m} {B : Shape (m+k+h)}
      (H : Ribbon a K B v N) (x : Space (Source .horizontal K B)) : Meeting a
      ((signal L a).port false (H.enter x))
      ((signal L a).port false (H.leave ((matrix .horizontal K B).toEuclideanLin x)))
  | horizontal {m h k v N : ℕ} {K : Shape m} {B : Shape (m+k+h)}
      (H : Ribbon a K B v N) (y : Space (Target .horizontal K B)) : Meeting a
      ((signal L a).port true (H.leave y))
      ((signal L a).port true (H.enter ((matrix .horizontal K B)ᴴ.toEuclideanLin y)))
  | idle (z : ℂ) : Meeting a
      (z • (signal L a).port false (Idle.standby (enough a)))
      (z • (signal L a).port false (Idle.standby (enough a)))

namespace Meeting

theorem choice {x y : State (dualSize a)} (h : Meeting L a x y) : (signal L a).Selection x y := by
  cases h with
  | vertical H x => exact .forward (H.forward x)
  | horizontal H y => exact .backward (H.backward y)
  | idle z => exact .idle z

theorem step {x y : State (dualSize a)} (h : Meeting L a x y) :
    dist (eval (Signal.double (Deck.physical L (enough a))) x) y ≤
      (tol a.r+tol a.r)*‖x‖ :=
  (signal L a).accurate (h.choice L)

variable {ι : Type} [Fintype ι] {tag : ι ↪ Bits t} {ε : ℝ}
    {A B : Point N (dualSize a+t)} {before after : Circuit (dualSize a+t)}

theorem fragment {P : Machine.Program} {req : Requests N (dualSize a+t)}
    (im : Images A B before after tag (Meeting L a) ε) (pos : 0 ≤ ε)
    (bound : ε+(tol a.r+tol a.r)+ε ≤ tol (localBits N p r))
    (run : Machine.Run P A.pc B.pc
      ((framed t (Signal.double (Deck.physical L (enough a))) before after).map Machine.token) k) :
    Budget.Fragment P req p r A B []
      (framed t (Signal.double (Deck.physical L (enough a))) before after) 1 k 0 :=
  im.piece (G := Signal.double (Deck.physical L (enough a)))
    (add_nonneg (tol_nonneg a.r) (tol_nonneg a.r)) pos (fun h => step L h) bound run

theorem cost (before after : Circuit (dualSize a+t)) :
    (framed t (Signal.double (Deck.physical L (enough a))) before after).length ≤
      before.length + 2*(10^42*(L.factor+1)*a.K*a.D^7) + after.length := by
  rw [Hardware.cost]
  have h := dual_cost L a t
  rw [Signal.machine,place_length] at h
  exact Nat.add_le_add_right (Nat.add_le_add_left h _) _

end Meeting
end Fourier.Staircase.Exchange.Hardware
