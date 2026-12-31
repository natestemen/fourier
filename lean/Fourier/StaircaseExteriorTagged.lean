import Fourier.StaircaseParticleLabels

/-!
# One public word from the two launches

The two signed tests inspect the tag wires in the second transfer bank.
Neither test depends on the geometry, the number of valid modes or the
degree. The bounds below include all test gates and the physical adjoints.
-/

open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Tagged
open FiniteExterior CliffordT CliffordT.Antisym Exterior Exterior.Padding Exterior.Batch
open Fmm.Square.Pulse (atLabel)
variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    {q t : ℕ} {a : Plan}
    (fit : data a ≤ q) (r l : Circuit q)

def circuit := (device a fit r l).exterior fit

theorem price (A : ℕ) (hr : r.length ≤ A*a.K*a.D^6) (hl : l.length ≤ A*a.K*a.D^6) :
    (circuit fit r l).length ≤ (3200128+2050*A)*a.K*a.D^7 :=
  (device a fit r l).gates fit A hr hl (Nat.zero_le _) (Nat.zero_le _)

theorem exact_length :
    (circuit fit r l).length = 2*(prepare a.height (Antisym.bits a)).length +
      ((2*a.rounds+1)*(r.length+l.length) + a.rounds*(2^a.height+2^a.height)) := by
  rw [circuit,Device.exterior,Antisym.length,Device.particles,Packet.length]
  change _ + ((2*a.rounds+1)*(r.length+l.length) +
    a.rounds*(((tests a false).word fit).length+((tests a true).word fit).length)) = _
  rw [test_length,test_length]

noncomputable section

def view (cap : t ≤ a.K) := Code.encode (tapeCode fit (bank a cap))

/-- Exact one-pass reference columns, and synthesis error on the joint
signal bank. The controlled circuit can share a workspace across lanes. -/
def Launch (cap : t ≤ a.K) (w : Circuit q) (f : Y ↪ Lane a t)
    (target : Matrix (Lane a t) Y ℂ) : Prop :=
  ∃ U : Op (Lane a t), Uᴴ * U = 1 ∧ U * atLabel f = target ∧
    Runs (view fit cap) (view fit cap) w (extend (2^a.height) U) (Device.allowance a)

variable (G : Fmm.Geometry a.d X Y) (cx : Fintype.card X ≤ a.K) (cy : Fintype.card Y ≤ a.K)
    (same : Fintype.card Y = Fintype.card X)

def Right : Prop :=
  Launch fit cx r (source a same) (atLabel (signals a cx cy (Fintype.card X)) *
    Fmm.uniform a G.right)

def Left : Prop :=
  Launch fit cx l (source a (X := X) rfl) (atLabel (signals a cx cy (Fintype.card X)) *
    Fmm.uniform a G.left)

variable {fit r l G cx cy same}

theorem acts (orth : G.matrixᴴ * G.matrix = 1)
    (hr : Right fit r G cx cy same) (hl : Left fit l G cx cy) :
    Acts a fit cy cx (device a fit r l).particles G.matrix := by
  obtain ⟨U,hu,up,ur⟩ := hr
  obtain ⟨V,hv,vp,vl⟩ := hl
  let d : Model (Ω := Lane a (Fintype.card X)) a G :=
    ⟨source a same,source a rfl,signals a cx cy _,U,V,hu,hv,up,vp⟩
  have ok : (device a fit r l).Correct fit (bank a cx) cy cx d :=
    ⟨aligned a cx same cy fit,aligned a cx rfl cx fit,ur,vl,
      fired a cx same false,fired a cx (X := X) rfl true⟩
  exact ok.acts orth

open DiagramWindow

variable {R S : YoungDiagram} (c : Compatible R S) (w : (window c).Placement a)

abbrev geometry : Fmm.Geometry a.d (window c).X (WithTop (window c).Y) :=
  (w.strict (windowNodes c) (windowWeights c)).geom

theorem count : Fintype.card (WithTop (window c).Y) = Fintype.card (window c).X := by
  change Fintype.card (Option (window c).Y) = _
  rw [Fintype.card_option,← (window c).free_card (windowNodes c) (windowWeights c)]

set_option maxHeartbeats 800000 in
theorem placed (hr : Right fit r (geometry c w) w.size (input_cap c w) (count c))
    (hl : Left fit l (geometry c w) w.size (input_cap c w))
    {h : ℕ} (le : Fintype.card (window c).Forced ≤ h)
    (hk : residual c h ≤ a.K) (x : Exterior.Space ((window c).In h)) :
    dist (eval (circuit fit r l) (entry c le w fit hk x))
      (exit c le w fit hk (((window c).block h).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have orth : (geometry c w).matrixᴴ * (geometry c w).matrix = 1 :=
    (w.strict (windowNodes c) (windowWeights c)).orthogonal.1
  exact placed_error c le w fit (acts orth hr hl) hk x

end
end Fourier.Staircase.Particle.Tagged
