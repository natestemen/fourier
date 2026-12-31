import Fourier.StaircaseExchangeSquare

/-!
# The actual computational basis of the exterior signal register

A sector label consists of the blank random seeds and the ordered list
of occupied dummy and real labels, padded with zero scratch. Appending
the geometry record leaves an ordinary bit string.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Exterior FiniteExterior Staircase.Cauchy Exterior.Batch
open CliffordT.Boolean.Arithmetic.Transfer

variable {α : Type} [LinearOrder α] [Fintype α]
    {a : Plan} {q k : ℕ}

def position (fit : wires a.height (Antisym.bits a) ≤ q)
    (cap : Fintype.card α ≤ a.K) (small : k ≤ a.K) : Exterior.Basis α k ↪ Bits q :=
  ((Padding.insert (Antisym.extent a small)).trans
    (Antisym.start (Antisym.labels a cap) a.height)).trans ⟨Source.pad fit,Source.pad_inj fit⟩

theorem pack_one {l N : ℕ} (e : l+k = N) (i : Exterior.Basis α k) :
    (Padding.packed α e).toEuclideanLin (EuclideanSpace.basisFun _ ℂ i) =
      EuclideanSpace.basisFun _ ℂ (Padding.insert e i) := by
  ext j
  simp [Matrix.toEuclideanLin,Matrix.toLpLin_apply,Padding.packed,
    EuclideanSpace.basisFun_apply,PiLp.single_apply]

theorem sector_one (fit : wires a.height (Antisym.bits a) ≤ q)
    (cap : Fintype.card α ≤ a.K) (small : k ≤ a.K) (i : Exterior.Basis α k) :
    Antisym.sector a fit cap small (EuclideanSpace.basisFun _ ℂ i) = ket (position fit cap small i) := by
  rw [Antisym.sector,pack_one,Antisym.input,LinearIsometry.coe_comp,Function.comp_apply,Code.basis,
    Source.embed_basis]
  rfl

def encoded (e : Deck.width a + Cauchy.scratch (Particle.Tagged.guarded a) ≤ q)
    (record : Bits (Deck.size a)) (cap : Fintype.card α ≤ a.K) (small : k ≤ a.K) :
    Exterior.Basis α k ↪ Bits (q+Deck.size a) :=
  (position (Deck.fit e) cap small).trans (Control.attach record q)

theorem encoded_at (e : Deck.width a + Cauchy.scratch (Particle.Tagged.guarded a) ≤ q)
    (record : Bits (Deck.size a)) (cap : Fintype.card α ≤ a.K) (small : k ≤ a.K)
    (i : Exterior.Basis α k) :
    Control.embed record q
      (Antisym.sector a (Deck.fit e) cap small (EuclideanSpace.basisFun _ ℂ i)) =
      ket (encoded e record cap small i) := by
  rw [sector_one,Control.basis]
  rfl

end Fourier.Staircase.Exchange.Hardware
