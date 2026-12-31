import Fourier.StaircasePortRaw

/-!
# Crossing on the common plateau description

The same word handles either orientation. The setup reads the profile
once to compute coordinates, then uses those coordinates to compute
the charges. The conjugation restores even the intermediate record.
The error is measured on the entire output including all work qubits.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Port.Plateau
open CliffordT CliffordT.Boolean DiagramWindow Exterior Exterior.Batch Cauchy Strip

variable {a : FiniteExterior.Plan} (A : Job (Cuts.extra a) (Compact.bits a))
    (o : ℕ) (hd : 0 < a.d)

def pin (b : FiniteExterior.Plan) : Fin (Cuts.extra b) := ⟨0,Nat.add_pos_left Nat.one_pos _⟩

abbrev wires :=
  Join.width A (Cuts.pairJob a o hd) (Phase.spare a) (pin a) (Compact.work a)

def word (K : Synthesis.Routine) : Circuit (wires A o hd) :=
  Join.gate A (Cuts.pairJob a o hd) (Phase.spare a) (pin a) (Compact.work a)
    (Phase.word a K)

def load (v : Bool) (T : Cuts.Table a) :
    State (Compact.work a) →ₗᵢ[ℂ] State (wires A o hd) :=
  Join.bulk A (Cuts.pairJob a o hd) (Phase.spare a) (pin a) (Compact.work a)
    (Cuts.profile a v T)

def label (v : Bool) (T : Cuts.Table a) (x : Bits (Compact.work a)) : Bits (wires A o hd) :=
  Fin.append (Source.pad (Compact.Place.room (Compact.work a)
    (Compact.bits a + Phase.aux a + Phase.spare a)
    (Join.job A (Cuts.pairJob a o hd) (Phase.spare a) (pin a)).size) x)
      (Cuts.profile a v T)

theorem column (v : Bool) (T : Cuts.Table a) (x : Bits (Compact.work a)) :
    load A o hd v T (ket x) = ket (label A o hd v T x) :=
  Join.column A (Cuts.pairJob a o hd) (Phase.spare a) (pin a) (Compact.work a)
    (Cuts.profile a v T) x

variable {s : Orientation} {R S : YoungDiagram} {h : ℕ}
    (c : Compatible (orient s R) (orient s S)) (le : Tail.fixed c ≤ h)
    (w : (window c).Placement a) (hk : residual c h ≤ a.K)
    {T : Cuts.Table a} (offset : w.offset = (o:ℝ))
    (fit : Cuts.Fits (orient s R) (orient s S) a.d o)
    (cov : Cuts.Covers (orient s R) (orient s S) T)
    (ready : A.program.answer A.output (Cuts.profile a (vertical s) T) = Compact.signed c w)

include offset fit cov ready in
theorem distance (K : Synthesis.Routine) (z y : State (Compact.work a)) :
    dist (eval (word A o hd K) (load A o hd (vertical s) T z)) (load A o hd (vertical s) T y) =
      dist (eval (Phase.word a K) (Raw.attach c w z)) (Raw.attach c w y) := by
  have e := Join.run A (Cuts.pairJob a o hd) (Phase.spare a) (pin a) (Compact.work a)
    (Cuts.profile a (vertical s) T) (Compact.signed c w) (Phase.pair c (vertical s) a)
    ready (Cuts.pair_ready c w offset fit cov (vertical s) hd) (Phase.word a K) z y
  unfold word load Raw.attach wires Join.width Phase.wires Phase.base Compact.qubits
  exact e

include hk offset fit cov ready in
theorem action (K : Synthesis.Routine) (x : Space ((window c).In h)) :
    dist (eval (word A o hd K) (load A o hd (vertical s) T (Raw.start c le w x)))
      (load A o hd (vertical s) T (Raw.finish c le w
        ((Sweep.Marks.core c h (decoration c)).toEuclideanLin x))) ≤
        tol a.r * ‖x‖ := by
  rw [distance A o hd c w offset fit cov ready]
  exact Raw.action c le w hk K x

end Fourier.Staircase.Port.Plateau
