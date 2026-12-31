import Fourier.StaircaseSweepBasis
import Fourier.StaircaseSweepInterface

/-!
# From signed label permutations to coherent sweep instructions

Only legal source or target occupations are enumerated. A sector with
empty source also has empty target by row orthogonality. There is no
promise on the circuit action outside the recorded subspaces.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Sweep.Site
open CliffordT Cauchy DiagramWindow Exterior.Batch RectangleSchedule.Geometry

variable {b N : ℕ} (S : Site b)

theorem sum_in {V : Type} [AddCommMonoid V] (u : S.Input → V) :
    (∑ i, u i) = ∑ z : S.Live, ∑ i : (physicalTile z.val).Source,
      u (S.crossing.incoming ⟨z.val,i⟩) := by
  letI : Fintype S.crossing.Sector := S.tags
  rw [← Equiv.sum_comp S.crossing.incoming u,Fintype.sum_sigma]
  symm
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro z hz
  apply Finset.sum_eq_zero
  intro i _
  exact False.elim (hz ⟨⟨z,⟨i⟩⟩,rfl⟩)

theorem sum_out {V : Type} [AddCommMonoid V] (u : S.Output → V) :
    (∑ i, u i) = ∑ z : S.Live, ∑ i : (physicalTile z.val).Target,
      u (S.crossing.outgoing ⟨z.val,i⟩) := by
  letI : Fintype S.crossing.Sector := S.tags
  rw [← Equiv.sum_comp S.crossing.outgoing u,Fintype.sum_sigma]
  symm
  refine Fintype.sum_of_injective Subtype.val Subtype.val_injective _ _ ?_ (fun _ => rfl)
  intro z hz
  apply Finset.sum_eq_zero
  intro i _
  change (physicalTile z).Target at i
  have eq := congrArg (fun M => M i i) (physicalTile z).compressed_rows
  dsimp only at eq
  rw [Matrix.mul_apply,Matrix.one_apply_eq] at eq
  obtain ⟨a,_,_⟩ := Finset.exists_ne_zero_of_sum_ne_zero (eq.trans_ne one_ne_zero)
  exact False.elim (hz ⟨⟨z,⟨a⟩⟩,rfl⟩)

variable (small : b ≤ 2*N) (p t : ℕ) (K : Synthesis.Routine)

def labelIn (q : ℕ) (z : S.Live) (i : (physicalTile z.val).Source) : Bits (fullSize b q) :=
  pad b q (Store.code b (bitReserve b) (S.crossing.incoming ⟨z.val,i⟩))

def cellIn (z : S.Live) (i : (physicalTile z.val).Source) :
    Bits (fullSize b (Deck.qubits (allocation N p t b))) :=
  Fin.append (Marks.bitsIn (S.corners z) (S.cap_forced z) (S.board z small p t)
    (S.cap_degree z N p t) i) (S.tag z)

def signIn (z : S.Live) (i : (physicalTile z.val).Source) : ℂ :=
  Marks.phaseIn (S.corners z) (decoration (S.corners z)) (S.cap_forced z) i

def OnIn (A : Circuit (fullSize b (Deck.qubits (allocation N p t b)))) : Prop :=
  ∀ z i, eval A (ket (S.labelIn _ z i)) = S.signIn z i • ket (S.cellIn small p t z i)

theorem lift_in (A : Circuit (fullSize b (Deck.qubits (allocation N p t b))))
    (ha : S.OnIn small p t A) (x : S.Input → ℂ) :
    eval A (recorded b (Deck.qubits (allocation N p t b)) x) =
      (S.physical small p t K).packed x := by
  rw [recorded,S.sum_in,map_sum,Engine.packed]
  refine Finset.sum_congr rfl fun z _ => ?_
  change eval A (∑ i, x (S.crossing.incoming ⟨z.val,i⟩) • ket (S.labelIn _ z i)) =
    Control.embed (S.tag z) _ (S.sourceState z small p t x)
  rw [sourceState,Marks.expand_in,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,ha,map_smul,map_smul,Control.basis]
  rfl

def labelOut (q : ℕ) (z : S.Live) (i : (physicalTile z.val).Target) : Bits (fullSize b q) :=
  pad b q (Store.code b (bitReserve b) (S.crossing.outgoing ⟨z.val,i⟩))

def cellOut (z : S.Live) (i : (physicalTile z.val).Target) :
    Bits (fullSize b (Deck.qubits (allocation N p t b))) :=
  Fin.append (Marks.bitsOut (S.corners z) (S.cap_forced z) (S.board z small p t)
    (S.cap_degree z N p t) i) (S.tag z)

def signOut (z : S.Live) (i : (physicalTile z.val).Target) : ℂ :=
  Marks.phaseOut (S.corners z) (decoration (S.corners z)) (S.cap_forced z) i

def OnOut (A : Circuit (fullSize b (Deck.qubits (allocation N p t b)))) : Prop :=
  ∀ z i, eval A (ket (S.labelOut _ z i)) = S.signOut z i • ket (S.cellOut small p t z i)

theorem lift_out (A : Circuit (fullSize b (Deck.qubits (allocation N p t b))))
    (ha : S.OnOut small p t A) (x : S.Output → ℂ) :
    eval A (recorded b (Deck.qubits (allocation N p t b)) x) =
      (S.physical small p t K).finished x := by
  rw [recorded,S.sum_out,map_sum,Engine.finished]
  refine Finset.sum_congr rfl fun z _ => ?_
  change eval A (∑ i, x (S.crossing.outgoing ⟨z.val,i⟩) • ket (S.labelOut _ z i)) =
    Control.embed (S.tag z) _ (S.targetState z small p t x)
  rw [targetState,Marks.expand_out,map_sum,map_sum]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [map_smul,ha,map_smul,map_smul,Control.basis]
  rfl

def signedAdapters (A B : Circuit (fullSize b (Deck.qubits (allocation N p t b))))
    (ha : S.OnIn small p t A) (hb : S.OnOut small p t B) :
    Adapters (S.physical small p t K) where
  enter := A
  leave := B
  input := S.lift_in small p t K A ha
  output := S.lift_out small p t K B hb

end Fourier.Staircase.Sweep.Site
