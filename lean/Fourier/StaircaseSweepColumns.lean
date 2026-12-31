import Fourier.StaircaseSweepHardware

/-!
# It suffices to implement each adapter on cut labels

The controls can be entangled across arbitrarily many spectators.
Only exact basis columns are required for the two layout changes.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Site
open CliffordT Cauchy DiagramWindow

variable {b N : ℕ} (S : Site b)

theorem start_sum (z : S.Live) (x : S.Input → ℂ) :
    S.start x z.val = ∑ i, x i • S.start (Pi.single i 1) z.val := by
  ext j
  simp only [start,WithLp.ofLp_toLp,WithLp.ofLp_sum,Finset.sum_apply,PiLp.smul_apply,
    smul_eq_mul,Pi.single_apply,mul_ite,mul_one,mul_zero]
  simp

theorem finish_sum (z : S.Live) (x : S.Output → ℂ) :
    S.finish x z.val = ∑ i, x i • S.finish (Pi.single i 1) z.val := by
  ext j
  simp only [finish,WithLp.ofLp_toLp,WithLp.ofLp_sum,Finset.sum_apply,PiLp.smul_apply,
    smul_eq_mul,Pi.single_apply,mul_ite,mul_one,mul_zero]
  simp

variable {q p t : ℕ}

private theorem lift_basis {ι : Type} [Fintype ι] [DecidableEq ι]
    (a : Circuit (fullSize b q)) (u : ι → Bits (fullSize b q))
    (v : S.Live → (ι → ℂ) → State q)
    (linear : ∀ z x, v z x = ∑ i, x i • v z (Pi.single i 1))
    (basis : ∀ i, eval a (EuclideanSpace.basisFun _ ℂ (u i)) =
      ∑ z, Control.embed (S.tag z) q (v z (Pi.single i 1))) (x : ι → ℂ) :
    eval a (∑ i, x i • EuclideanSpace.basisFun _ ℂ (u i)) =
      ∑ z, Control.embed (S.tag z) q (v z x) := by
  rw [map_sum]
  trans ∑ i, ∑ z, x i • Control.embed (S.tag z) q (v z (Pi.single i 1))
  · refine Finset.sum_congr rfl fun i _ => ?_
    rw [map_smul,basis]
    have distribute (f : S.Live → State (fullSize b q)) :
        x i • ∑ z, f z = ∑ z, x i • f z := by rw [Finset.smul_sum]
    exact distribute (fun z => Control.embed (S.tag z) q (v z (Pi.single i 1)))
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun z _ => ?_
  rw [linear z x,map_sum]
  simp only [map_smul]
  rfl

def columns (E : S.Engine N p t q) (a d : Circuit (fullSize b q))
    (lin : ∀ z x, E.input z x = ∑ i, x i • E.input z (Pi.single i 1))
    (lout : ∀ z x, E.output z x = ∑ i, x i • E.output z (Pi.single i 1))
    (before : ∀ i : S.Input, eval a (EuclideanSpace.basisFun _ ℂ
      (pad b q (Store.code b (bitReserve b) i))) = E.packed (Pi.single i 1))
    (after : ∀ i : S.Output, eval d (EuclideanSpace.basisFun _ ℂ
      (pad b q (Store.code b (bitReserve b) i))) = E.finished (Pi.single i 1)) :
    Adapters E where
  enter := a
  leave := d
  input := S.lift_basis a (fun i => pad b q (Store.code b (bitReserve b) i)) E.input lin before
  output := S.lift_basis d (fun i => pad b q (Store.code b (bitReserve b) i)) E.output lout after

end Fourier.Staircase.Sweep.Site
