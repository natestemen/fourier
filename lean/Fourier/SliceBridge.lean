import Fourier.SliceDelta

/-!
# Replacing a whole singleton rectangle by a grouped rectangle

The initial placement columns synthesize the physical mask state.
The adjoint grouped placement extracts the shorter input, and only the
grouped rectangle is crossed. The two output embeddings then run in
reverse order. Identifying ranks is pure reindexing. The singleton
rectangle and the suffix induction appear only in the proof.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Young Young.Cut.Panel Young.StripSeed Contents Geometry Edge Geometry.EndSpace

variable {m m' k k' n n' : ℕ}

def moveMask (a : m = m') (b : k = k') :
    Young.Cut.Space m k ≃ₗ[ℂ] Young.Cut.Space m' k' := by
  subst m' k'
  exact LinearEquiv.refl _ _

def moveLabel (e : n = n') : (Label n → ℂ) ≃ₗ[ℂ] (Label n' → ℂ) := by
  subst n'
  exact LinearEquiv.refl _ _

theorem moveLabel_eq (e : n = n') (z : Label n → ℂ) :
    moveLabel e z = e ▸ z := by subst n';rfl

theorem resize (a : m = m') (b : k = k') (e : n = n')
    (c : n = m+k) (d : n' = m'+k') (u : Young.Cut.Space m k) :
    Young.Cut.sweepAt d (moveMask a b u) = moveLabel e (Young.Cut.sweepAt c u) := by
  subst m' k' n'
  rfl

variable {g h : Geometry} {r q R Q : ℕ} (s : g.Opposite r q) (t : h.Opposite R Q)
  (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q)

def prepare : (g.Ends × g.OpenInput r q → ℂ) →ₗ[ℂ] g.Physical q 0 where
  toFun := boundaryInput s
  map_add' u v := by
    funext p l
    exact congrFun ((basis s (u+v)).symm.trans
      ((map_add _ u v).trans (congrArg₂ (· + ·) (basis s u) (basis s v)))) (p,l)
  map_smul' c u := by
    funext p l
    exact congrFun ((basis s (c • u)).symm.trans
      ((map_smul _ c u).trans (congrArg (c • ·) (basis s u)))) (p,l)

theorem rest_eq (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) :
    g.rest q 0 = h.rest Q 0 := by rw [rest,rest,a,e]

def position (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) :=
  moveMask a (rest_eq a e)

def compressInput (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) :=
  (encoder t).comp ((position a e).toLinearMap.comp (prepare s))

def grouped (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) :=
  (Wave.read (endProfile (g := g) (r := r) (q := q))).comp
    ((moveLabel e.symm).symm.toLinearMap.comp
      ((Wave.synth endProfile).comp ((onEnds t).toLinearMap.comp (compressInput s t a e))))

variable (x : g.Ends × g.OpenInput r q → ℂ)

theorem shifted (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) :
    Young.Cut.sweepAt (h.rank_rest (Nat.zero_le Q)) (position a e (boundaryInput s x)) =
      moveLabel e.symm (boundaryOutput (onEnds s x)) := by
  rw [position,resize _ _ e.symm (g.rank_rest (Nat.zero_le q)),sweep_ends]

def Fits (t : h.Opposite R Q) (e : h.rank Q = g.rank q) (s : g.Opposite r q)
    (x : g.Ends × g.OpenInput r q → ℂ) :=
  ∃ v, boundaryOutput (onEnds t v) = moveLabel e.symm (boundaryOutput (onEnds s x))

include a in
theorem covered (ok : Fits t e s x) :
    boundaryInput t (compressInput s t a e x) = position a e (boundaryInput s x) := by
  obtain ⟨v,hv⟩ := ok
  have eq : position a e (boundaryInput s x) = boundaryInput t v := by
    apply Function.LeftInverse.injective
      (show Function.LeftInverse _ _ from Young.Cut.undoAt (h.rank_rest (Nat.zero_le Q)))
    rw [shifted,sweep_ends,hv]
  change boundaryInput t (encode t (position a e (boundaryInput s x))) = _
  rw [eq,encode_input]

theorem grouped_eq (ok : Fits t e s x) : grouped s t a e x = onEnds s x := by
  change Wave.read endProfile ((moveLabel e.symm).symm
    (boundaryOutput (onEnds t (compressInput s t a e x)))) = _
  rw [← sweep_ends,covered s t a e x ok,shifted,LinearEquiv.symm_apply_apply,
    boundaryOutput,end_orthonormal.extract]

theorem onEnds_pin (d : g.Ends) (f : g.OpenInput r q → ℂ) :
    onEnds s (pin d f) = pin d (Geometry.rectangle s f) := by
  funext b
  obtain ⟨c,y⟩ := b
  change Geometry.rectangle s (fun i => pin d f (c,i)) y = _
  by_cases eq : c = d
  · subst c; simp [pin]
  · have zero : (fun i => pin d f (c,i)) = 0 := by funext i;simp [pin,eq]
    rw [zero,map_zero]
    simp [pin,eq]

def readAt {I J : Type} (i : I) : (I × J → ℂ) →ₗ[ℂ] J → ℂ where
  toFun f j := f (i,j)
  map_add' _ _ := rfl
  map_smul' _ _ := rfl

def run (a : g.rank 0 = h.rank 0) (e : h.rank Q = g.rank q) (d : g.Ends) :=
  (readAt d).comp ((grouped s t a e).comp (pin d))

theorem grouped_signed (T : Fill g.right) (U : Fill g.left)
    (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    (balance : h.rank Q = rowRank h R) {T' : Fill h.right} {U' : Fill h.left}
    (f : g.OpenInput r q → ℂ)
    (ok : EndSpace.Supported h R Q T' U'
      (e.symm ▸ output last thin T U (Geometry.rectangle s f) : Label (h.rank Q) → ℂ)) :
    grouped s t a e (pin (T,U) f) = pin (T,U) (Geometry.rectangle s f) := by
  rw [← onEnds_pin]
  apply grouped_eq
  rw [Fits,onEnds_pin,pinned last thin,moveLabel_eq]
  exact ⟨(onEnds t).symm (Wave.read endProfile _),by
    rw [LinearEquiv.apply_symm_apply];exact EndSpace.complete balance ok⟩

theorem run_eq (T : Fill g.right) (U : Fill g.left)
    (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    (balance : h.rank Q = rowRank h R) {T' : Fill h.right} {U' : Fill h.left}
    (f : g.OpenInput r q → ℂ)
    (ok : EndSpace.Supported h R Q T' U'
      (e.symm ▸ output last thin T U (Geometry.rectangle s f) : Label (h.rank Q) → ℂ)) :
    run s t a e (T,U) f = Geometry.rectangle s f := by
  rw [run,LinearMap.comp_apply,LinearMap.comp_apply,grouped_signed s t a e T U last thin balance f ok]
  funext x
  simp [readAt,pin]

theorem run_target (T : Fill g.right) (U : Fill g.left)
    (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    (balance : h.rank Q = rowRank h R) {T' : Fill h.right} {U' : Fill h.left}
    (f : g.OpenInput r q → ℂ) (w : g.OpenOutput r q → ℂ)
    (eq : w = Geometry.rectangle s f)
    (ok : EndSpace.Supported h R Q T' U' (e.symm ▸ output last thin T U w : Label (h.rank Q) → ℂ)) :
    run s t a e (T,U) f = w := by
  subst w
  exact run_eq s t a e T U last thin balance f ok

end Fourier.RectangleSchedule.UnitGrid.Slice
