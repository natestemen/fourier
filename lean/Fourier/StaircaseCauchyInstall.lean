import Fourier.StaircaseCauchyWrite

/-!
# Installation of the complete Cauchy mass workspace

The mass oracle is run on the raw record words. Its actual retained
state is used throughout a launch. Its adjoint is charged when the
record is returned. This interface does not require a precomputed
table of roots, angles or synthesized rotations.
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
variable {n m k q : ℕ}

theorem beside (G : Circuit k) (x : Bits n) (v : Bits m) (y z : Bits k)
    (e : eval G (ket y) = ket z) :
    eval (place ((Writer.tail m k).trans (Writer.tail n (m+k))) G)
      (ket (Fin.append x (Fin.append v y))) = ket (Fin.append x (Fin.append v z)) := by
  apply place_basis
  · intro i off
    cases i using Fin.addCases with
    | left j => rw [Fin.append_left,Fin.append_left]
    | right j =>
      rw [Fin.append_right,Fin.append_right]
      cases j using Fin.addCases with
      | left j => rw [Fin.append_left,Fin.append_left]
      | right j => exact (off ⟨j,rfl⟩).elim
  · simp only [Writer.tail,Function.Embedding.coe_trans,Function.Embedding.coeFn_mk,
      ← Function.comp_assoc,show ∀ (p : Bits (m+k)), Fin.append x p ∘ Fin.natAdd n = p from
        fun p => funext fun i => Fin.append_right _ _ _,
      show ∀ (p : Bits k), Fin.append v p ∘ Fin.natAdd m = p from
        fun p => funext fun i => Fin.append_right _ _ _]
    exact e

theorem wider (G : Circuit m) (fit : m ≤ q) (x y : Bits m) (e : eval G (ket x) = ket y) :
    eval (place (Source.wires fit) G) (ket (Source.pad fit x)) = ket (Source.pad fit y) := by
  rw [ket,← Source.embed_basis,Source.run,show eval G (EuclideanSpace.basisFun _ ℂ x) = _ from e]
  exact Source.embed_basis fit y

theorem literal_loaded (f : n+m ≤ q) (fit : n ≤ q) (x : Bits n) (v : Bits m) :
    eval (Writer.literal ((Writer.tail n m).trans (Source.wires f)) v)
      (ket (Source.pad fit x)) = ket (Source.pad f (Fin.append x v)) :=
  Writer.literal_clean f x v

def seed (a : Plan) : Particle.Seeds a := by
  have e : 2^a.height ≤ 2^Antisym.bits a := Nat.pow_le_pow_right (by decide)
    (by have := Particle.Tagged.room a; omega)
  let f : Fin (2^a.height) ↪ Fin (2^Antisym.bits a) := ⟨Fin.castLE e,
    fun _ _ h => Fin.castLE_inj.mp h⟩
  exact ⟨Finset.univ.map f,by simp⟩

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    [LinearOrder (Option Y)] (S : Strict a X Y)
    (enough : width a + scratch (guarded a) ≤ q)

def fit (enough : width a + scratch (guarded a) ≤ q) : data a ≤ q :=
  (Nat.le_add_right (data a) (size a)).trans (Machine.room enough)

def install := place (Source.wires (Machine.room enough))
  (place (massLoc a) (Particle.Tagged.massWord a))
def sufficient : data a + size a ≤ q := Machine.room enough
def write := Writer.literal ((Writer.tail (data a) (size a)).trans (Source.wires (sufficient enough))) (initial S)
def load := write S enough ++ install enough

omit [LinearOrder (Option Y)] in
theorem mass_column :
    eval (Particle.Tagged.massWord a) (ket (massInput S)) = ket (massOutput S) :=
  image_basis (Star.guardedData S) (massOrder S)

theorem loaded (x : Bits (data a)) :
    eval (place (massLoc a) (Particle.Tagged.massWord a)) (ket (Fin.append x (initial S))) =
      ket (Fin.append x (prepared S)) :=
  beside (Particle.Tagged.massWord a) x (pack (records S)) (massInput S) (massOutput S)
    (mass_column S)

theorem embed_loaded (x : Bits (data a)) :
    eval (install enough) (ket (Source.pad (Machine.room enough) (Fin.append x (initial S)))) =
      ket (Source.pad (Machine.room enough) (Fin.append x (prepared S))) :=
  wider (place (massLoc a) (Particle.Tagged.massWord a)) (Machine.room enough)
    _ _ (loaded S x)

theorem write_loaded (x : Bits (data a)) :
    eval (Writer.literal ((Writer.tail (data a) (size a)).trans
      (Source.wires (sufficient enough))) (initial S)) (ket (Source.pad (fit enough) x)) =
      ket (Source.pad (sufficient enough) (Fin.append x (initial S))) :=
  literal_loaded (n := data a) (m := size a) (q := q) (sufficient enough) (fit enough) x (initial S)

theorem aligned (t : Particle.Seeds a) (z : Fin (2^a.height) → Particle.Tagged.Both a (Fintype.card X)) :
    (machine a (prepared S)).E.encode (t,Address.raw a S.cap ∘ z) =
      Fin.append (bank a S.cap (t,z)) (prepared S) :=
  congrArg (fun x => Fin.append x (prepared S)) (Carrier.aligned a S.cap t z)

theorem middle_eq (x : Bits (data a)) :
    Source.pad (sufficient enough) (Fin.append x (initial S)) =
      Source.pad (Machine.room enough) (Fin.append x (initial S)) := rfl

theorem write_eq (x : Bits (data a)) :
    eval (write S enough) (ket (Source.pad (fit enough) x)) =
      ket (Source.pad (Machine.room enough) (Fin.append x (initial S))) := by
  rw [write]
  exact (write_loaded S enough x).trans (congrArg ket (middle_eq S enough x))

theorem setup :
    Star.setup (machine a (prepared S)) enough (fit enough) S.cap (load S enough) := by
  intro t z
  have eq := congrArg (eval (install enough)) (write_eq S enough (bank a S.cap (t,z)))
  have e := congrArg (fun x => ket (Source.pad (Machine.room enough) x)) (aligned S t z)
  rw [load,eval_append]
  exact eq.trans ((embed_loaded S enough (bank a S.cap (t,z))).trans e.symm)

variable (K : Routine)

def pulses := Star.pulses (machine a (prepared S)) K enough (fit enough) (load S enough)
  (table a true) (table a false)

set_option maxHeartbeats 600000 in
theorem acts :
    Antisym.Acts a (fit enough) (Star.cap S) S.cap (pulses S enough K) S.geom.matrix := by
  let M := machine a (prepared S)
  have held : ∀ t z, M.E.encode (t,z) ∘ massLoc a =
      image (Star.guardedData S) (massOrder S) := mass_held S
  have r := resident M.E held (seed a)
  exact Star.acts S M K enough (fit enough) (load S enough) (table a true) (table a false)
    (installed held (seed a)) r (mount_right S) (mount_left S) (setup S enough)

def circuit := Antisym.sandwich (fit enough) (pulses S enough K)

set_option maxHeartbeats 600000 in
theorem sector {l : ℕ} (small : l ≤ a.K)
    (x : Exterior.Space (Exterior.Basis (Option Y) l)) :
    dist (eval (circuit S enough K) (Antisym.sector a (fit enough) (Star.cap S) small x))
      (Antisym.sector a (fit enough) S.cap small
        ((Exterior.compound l S.geom.matrix).toEuclideanLin x)) ≤ tol a.r * ‖x‖ := by
  have h := S.orthogonal.1
  let eye (d : DecidableEq (Option Y)) : Matrix (Option Y) (Option Y) ℂ :=
    letI := d
    1
  have e := h.trans (congrArg eye (Subsingleton.elim _
    (inferInstance : LinearOrder (Option Y)).toDecidableEq))
  exact Antisym.sector_error a (fit enough) (Star.cap S) S.cap (U := S.geom.matrix) e (acts S enough K) small x

end Deck
end Fourier.Staircase.Cauchy
