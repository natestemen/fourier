import Fourier.StaircaseCauchyInstall
import Fourier.StaircaseCauchyUniformWord

/-!
# Geometry-independent parallel star circuit

One public CNOT array reads the retained input. All remaining lists
are placed at fixed addresses. The same list therefore works with a
superposition of different records, ranks and degrees.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open CliffordT.Synthesis Fmm.Shared
open Particle.Tagged (guarded data view bank)
open Fmm.Square.Pulse (atLabel isometry)
open Fmm.Integer
namespace Deck
variable {a : Plan} {q : ℕ} (K : Routine) (enough : width a + scratch (guarded a) ≤ q)

def readWord : Circuit (q+size a) :=
  Control.copy ((Writer.tail (data a) (size a)).trans (Source.wires (sufficient enough))) ++
    place (Control.front q (size a)) (install enough)

def joint (right : Bool) :=
  readWord enough ++ place (Control.front q (size a)) (worker K enough right) ++
    reverse (readWord enough)

def program : Particle.Packet (q+size a) where
  right := joint K enough true
  left := joint K enough false
  testRight := place (Control.front q (size a)) ((Particle.Tagged.tests a false).word (fit enough))
  testLeft := place (Control.front q (size a)) ((Particle.Tagged.tests a true).word (fit enough))

def transfer := place (Control.front q (size a)) (Antisym.run (fit enough))
def physical := transfer enough ++ (program K enough).program a.rounds ++ reverse (transfer enough)

variable {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    [LinearOrder (Option Y)] (S : Strict a X Y)

theorem load_run : Control.Runs (initial S) (readWord enough) (load S enough) :=
  (Control.copy_run (initial S) _).append (Control.place_run _ _)

theorem joint_run (right : Bool) : Control.Runs (initial S) (joint K enough right)
    (Star.launch (machine a (prepared S)) K enough (load S enough) (table a right) right) := by
  rw [joint,worker_eq K enough (prepared S)]
  exact ((load_run enough S).append (Control.place_run _ _)).append (load_run enough S).reverse

theorem linked : Control.Linked (initial S) (program K enough)
    (Particle.Tagged.device a (fit enough)
      (Star.launch (machine a (prepared S)) K enough (load S enough) (table a true) true)
      (Star.launch (machine a (prepared S)) K enough (load S enough) (table a false) false)).packet :=
  ⟨joint_run K enough S true,joint_run K enough S false,Control.place_run _ _,Control.place_run _ _⟩

theorem physical_run : Control.Runs (initial S) (physical K enough) (circuit S enough K) := by
  have h : Control.Runs (initial S) (transfer enough) (Antisym.run (fit enough)) :=
    Control.place_run _ _
  exact (h.append ((linked K enough S).all a.rounds)).append h.reverse

theorem exterior {l : ℕ} (small : l ≤ a.K)
    (x : Exterior.Space (Exterior.Basis (Option Y) l)) :
    dist (eval (physical K enough)
      (Control.embed (initial S) q (Antisym.sector a (fit enough) (Star.cap S) small x)))
      (Control.embed (initial S) q (Antisym.sector a (fit enough) S.cap small
        ((Exterior.compound l S.geom.matrix).toEuclideanLin x))) ≤ tol a.r * ‖x‖ := by
  rw [physical_run K enough S,(Control.embed (initial S) q).isometry.dist_eq]
  exact sector S enough K small x

end Deck
end Fourier.Staircase.Cauchy
