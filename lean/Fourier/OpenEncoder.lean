import Fourier.OutputSpan

/-!
# Compressing a signed input by its actual open columns

The encoder is the adjoint of the explicit initial mask states. No
suffix transform appears in the encoder or its inverse. The suffix
enters the proof that the compressed circuit acts on the whole promised
space, and that all coordinates can be recovered without projection loss.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry.EndSpace
open Young Contents Young.Cut.Panel Edge

variable {g : Geometry} {r q : ℕ} (s : g.Opposite r q)

abbrev Index (g : Geometry) (q : ℕ) :=
  Young.Cut.Mask (g.rank 0) (g.rest q 0) × Label (g.rank 0)

def entry (a : g.Ends × g.OpenInput r q) (l : Index g q) :=
  boundaryInput s (Pi.single a 1) l.1 l.2

theorem entry_orthonormal : Wave.Orthonormal (entry s) := by
  intro a b
  rw [Fintype.sum_prod_type]
  simpa [entry,Pi.single_apply,eq_comm] using enter_inner s (Pi.single a 1) (Pi.single b 1)

def encode (f : g.Physical q 0) := Wave.read (entry s) (Function.uncurry f)

theorem basis (v : g.Ends × g.OpenInput r q → ℂ) :
    Wave.synth (entry s) v = Function.uncurry (boundaryInput s v) := by
  let f := fun a : g.Ends × g.OpenInput r q => boundaryInput s (Pi.single a 1)
  have eq : ∑ a, v a • f a = boundaryInput s v := by
    let e := g.rank_rest (Nat.zero_le q)
    apply Function.LeftInverse.injective
      (show Function.LeftInverse (Young.Cut.reverseAt e) (Young.Cut.sweepAt e) from
        Young.Cut.undoAt e)
    funext l
    rw [Young.Cut.sweepAt_sum,sweep_ends]
    have base : ∑ a, v a • (Pi.single a 1 : g.Ends × g.OpenInput r q → ℂ) = v := by
      funext a
      simp [Finset.sum_apply,Pi.single_apply]
    have ev := congrArg (fun u => boundaryOutput (onEnds s u) l) base
    simp only [boundaryOutput,map_sum,map_smul,Finset.sum_apply,Pi.smul_apply,
      smul_eq_mul] at ev
    simpa only [f,sweep_ends,boundaryOutput] using ev
  rw [← eq]
  funext l
  simp [Wave.synth,Function.uncurry,Finset.sum_apply,f,entry]

theorem encode_input (v : g.Ends × g.OpenInput r q → ℂ) :
    encode s (boundaryInput s v) = v := by
  rw [encode,← basis,(entry_orthonormal s).extract]

def encoder : g.Physical q 0 →ₗ[ℂ] (g.Ends × g.OpenInput r q → ℂ) where
  toFun := encode s
  map_add' f h := map_add (Wave.read (entry s)) (Function.uncurry f) (Function.uncurry h)
  map_smul' c f := map_smul (Wave.read (entry s)) c (Function.uncurry f)

def compressed : g.Physical q 0 →ₗ[ℂ] (Label (g.rank q) → ℂ) :=
  (Wave.synth endProfile).comp ((onEnds s).toLinearMap.comp (encoder s))

def backward (z : Label (g.rank q) → ℂ) : g.Physical q 0 :=
  boundaryInput s ((onEnds s).symm (Wave.read endProfile z))

theorem on_input (v : g.Ends × g.OpenInput r q → ℂ) :
    compressed s (boundaryInput s v) = boundaryOutput (onEnds s v) := by
  change boundaryOutput (onEnds s (encode s (boundaryInput s v))) = _
  rw [encode_input]

theorem on_output (v : g.Ends × g.OpenOutput r q → ℂ) :
    backward s (boundaryOutput v) = boundaryInput s ((onEnds s).symm v) := by
  rw [backward,boundaryOutput,end_orthonormal.extract]

variable {T : Fill g.right} {U : Fill g.left} (last : g.rank q = rowRank g r)
  {z : Label (g.rank q) → ℂ} {f : g.Physical q 0}

include last in
theorem inverse_signed (h : Supported g r q T U z) :
    backward s z = Young.Cut.reverseAt (g.rank_rest (Nat.zero_le q)) z := by
  rw [backward,← reverse_ends,complete last h]

include last in
theorem lossless (h : Supported g r q T U (Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) f)) :
    boundaryInput s (encode s f) = f := by
  have e := (inverse_signed s last h).trans (Young.Cut.undoAt _ _)
  unfold backward at e
  exact (congrArg (fun x => boundaryInput s (encode s x)) e).symm.trans
    ((congrArg (boundaryInput s) (encode_input s _)).trans e)

include last in
theorem forward_signed (h : Supported g r q T U (Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) f)) :
    compressed s f = Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) f := by
  conv_lhs => rw [← lossless s last h]
  rw [on_input,← sweep_ends,lossless s last h]

include last in
theorem clean_signed (h : Supported g r q T U (Young.Cut.sweepAt (g.rank_rest (Nat.zero_le q)) f)) :
    backward s (compressed s f) = f := by
  rw [forward_signed s last h,inverse_signed s last h,Young.Cut.undoAt]

end Fourier.RectangleSchedule.Geometry.EndSpace
