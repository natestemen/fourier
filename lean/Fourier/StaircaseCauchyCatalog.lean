import Fourier.StaircaseCauchyLaunch

/-!
# Reading a single mass installation in both launch directions

The record projection does not depend on lane bits or descriptor
queries. The initial coordinate table is allowed in any injected order.
The two resulting dictionaries include the implicit star column.
-/

noncomputable section
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Fmm Fmm.Rect Fmm.Shared Fmm.Integer
variable {a : Plan} {m n k h : ℕ} {X Y T : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] {S : Strict a X Y}
    (C : Catalog a m 0 h) (E : LaneMap T n m k)

def read (side : Bool) (t : T) : Dictionary (h+1) a.d :=
  (C.bank side (fun _ _ => C.z) (fun _ _ => C.z)).dictionary (E.encode (t,fun _ _ => false))

variable {C E}

theorem loaded {p : X ⊕ Y ↪ Fin (2^h)} {t : T}
    (valid : C.Valid S p (E.encode (t,fun _ _ => false))) :
    Loaded S (read C E true t) (read C E false t) :=
  ⟨⟨Catalog.rowPos p,(valid.rows (fun _ _ => C.z) (fun _ _ => C.z)).models⟩,
   ⟨Catalog.colPos p,(valid.cols (fun _ _ => C.z) (fun _ _ => C.z)).models⟩⟩

def raw (S : Strict a X Y) (p : X ⊕ Y ↪ Fin (2^height a)) :=
  Raw.input S p

def catalog (loc : Fin (Physical.wires a) ↪ Fin m) :=
  MassCircuit.fields (Physical.src a) (height a) loc

def image (S : Strict a X Y) (p : X ⊕ Y ↪ Fin (2^height a)) :=
  MassCircuit.ready (Physical.src a) (height a) (raw S p)

variable {p : X ⊕ Y ↪ Fin (2^height a)} {loc : Fin (Physical.wires a) ↪ Fin m}
    (held : ∀ t z, E.encode (t,z) ∘ loc = image S p)

include held in
theorem installed (t : T) :
    Loaded S (read (catalog (a := a) loc) E true t)
      (read (catalog (a := a) loc) E false t) :=
  loaded (p := (Raw.ordered S p).pos)
    (MassCircuit.valid (I := Physical.src a) (held t _) (Raw.encodes S p))

include held in
theorem fixed (t : T) (z : Fin k → Bits n) :
    (catalog (a := a) loc).Fixed (E.encode (t,z)) (E.encode (t,fun _ _ => false)) :=
  Catalog.same_install (I := Physical.src a) (Raw.encodes S p).one (Raw.encodes S p).zero
    (held t z) (held t _)

theorem image_basis (S : Strict a X Y) (p : X ⊕ Y ↪ Fin (2^height a)) :
    eval (MassCircuit.install (Physical.src a) (height a))
      (Exterior.Batch.ket (Physical.state a (raw S p) (fun _ _ => false))) =
      Exterior.Batch.ket (image S p) :=
  MassCircuit.install_eq _ _ _

end Fourier.Staircase.Cauchy
