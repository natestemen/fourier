import Fourier.StaircaseParticleLayout

/-!
# Binary signal addresses in the tagged layout

The payload has public fields for the descriptor, two flag bits, and
two label ranks. The private miss states retain their source. All
four cases fit in the label bank already used for antisymmetrization.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle.Tagged
open FiniteExterior CliffordT CliffordT.Antisym
variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (a : Plan)

theorem payload_fits : a.J * (4 * (2^a.height * 2^a.height)) ≤ 2^payload a := by
  have h := levels a.round (show 2^a.height ≤ a.round.K from le_rfl)
  have hj : Layout.ceilLog (4*a.d+4) ≤ a.d+2 := by
    apply Layout.ceilLog_le_iff.mpr
    rw [pow_add]
    have := Nat.lt_two_pow_self (n := a.d)
    omega
  have d : a.d+2+a.round.f ≤ a.round.D := by
    change a.d+2+width a.round.K ≤ 2+a.d+width a.round.K+a.r
    omega
  have hsum : Layout.ceilLog (4*a.d+4) + (2+(a.height+a.height)) ≤ payload a := by
    unfold payload Antisym.bits seedBits
    omega
  rw [Plan.J,show 4 = 2^2 from rfl,← pow_add,← pow_add,← pow_add]
  exact Nat.pow_le_pow_right (by decide) hsum

def address (cap : Fintype.card X ≤ a.K) : X ↪ Fin (2^a.height) where
  toFun i := (Antisym.rank i).castLE (cap.trans a.covered)
  inj' := by
    intro i j h
    apply (Fintype.orderIsoFinOfCardEq X rfl).symm.injective
    exact Fin.castLE_inj.mp h

abbrev Rank (a : Plan) := Fin (2^a.height)

def nilRank : Rank a := ⟨0,Nat.two_pow_pos _⟩

variable (cx : Fintype.card X ≤ a.K) (cy : Fintype.card Y ≤ a.K)

def record : Fmm.Signal X Y → Fin 4 × Rank a × Rank a
  | .inl (i,j) => (0,address a cx i,address a cy j)
  | .inr (.inl (i,j)) => (1,address a cx i,address a cy j)
  | .inr (.inr (.inl i)) => (2,address a cx i,nilRank a)
  | .inr (.inr (.inr j)) => (3,nilRank a,address a cy j)

theorem record_inj : Function.Injective (record a cx cy) := by
  rintro (⟨i,j⟩|⟨i,j⟩|i|j) (⟨u,v⟩|⟨u,v⟩|u|v) <;>
    norm_num [record,(address a cx).injective.eq_iff,(address a cy).injective.eq_iff]
  all_goals intro h; exact absurd h (by decide)

def merge : (Fin a.J × Fin 4 × Rank a × Rank a) ≃
    Fin (a.J * (4 * (2^a.height * 2^a.height))) :=
  ((Equiv.prodCongr (Equiv.refl _) ((Equiv.prodCongr (Equiv.refl _)
    finProdFinEquiv).trans finProdFinEquiv))).trans finProdFinEquiv

def signals (t : ℕ) : Fin a.J × Fmm.Signal X Y ↪ Lane a t where
  toFun x := toLex (.inr ((merge a (x.1,record a cx cy x.2)).castLE (payload_fits a)))
  inj' := by
    intro x y h
    have h' := Sum.inr.inj (toLex.injective h)
    have e := (merge a).injective (Fin.castLE_inj.mp h')
    exact Prod.ext (Prod.mk.inj e).1 (record_inj a cx cy (Prod.mk.inj e).2)

end Fourier.Staircase.Particle.Tagged
