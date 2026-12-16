import Fourier.SeedSpectator
import Fourier.SeedCircuit

/-!
# Sandwiching the batched particle circuit by signed transfers

The middle word acts on ordinary tuples with a common sorted-key
spectator. Its error is required on the full clean tuple space.
Preparation, unpreparation and any additional workspace are physical
qubit operations. The terminal comparison includes the entire tape.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.CliffordT.Antisym
open Boolean.Arithmetic.Transfer Exterior Exterior.Seed
variable {α β : Type} [LinearOrder α] [LinearOrder β] [Fintype α] [Fintype β]
    {h w q p : ℕ} (fit : wires h w ≤ q)
    (e : α ↪o Codeword w) (f : β ↪o Codeword w)

def input : Space (Basis α (2^h)) →ₗᵢ[ℂ] State q :=
  (Source.embed fit).comp (Code.encode (start e h))

def tuples : Space (Basis (Codeword w) (2^h) × (Fin (2^h) → α)) →ₗᵢ[ℂ] State q :=
  (Source.embed fit).comp (Code.encode (image e h))

def run := place (Source.wires fit) (prepare h w)

def sandwich (G : Circuit q) := run fit ++ G ++ reverse (run fit)

theorem length (G : Circuit q) :
    (sandwich fit G).length = 2*(prepare h w).length + G.length := by
  rw [sandwich,List.length_append,List.length_append,reverse_length,run,place_length]
  omega

theorem launch (prec : 2*h+2*p ≤ w) (x : Space (Basis α (2^h))) :
    dist (eval (run fit) (input fit e x)) (tuples fit e (prepared (2^w) x)) ≤
      ((2:ℝ)^p)⁻¹ * ‖x‖ := by
  change dist (eval (run fit) (Source.embed fit (Code.encode (start e h) x)))
    (Source.embed fit (Code.encode (image e h) _)) ≤ _
  rw [run,Source.run,
    (Source.embed _).isometry.dist_eq]
  exact error e prec x

theorem error_bound (G : Circuit q) {U : Matrix β α ℂ} (hU : Uᴴ * U = 1)
    (prec : 2*h+2*p ≤ w) {η : ℝ} (hη : 0 ≤ η)
    (middle : ∀ z : Space (Basis (Codeword w) (2^h) × (Fin (2^h) → α)),
      dist (eval G (tuples fit e z)) (tuples fit f (along U z)) ≤ η * ‖z‖)
    (x : Space (Basis α (2^h))) :
    dist (eval (sandwich fit G) (input fit e x))
      (input fit f ((compound (2^h) U).toEuclideanLin x)) ≤
      (η+2*((2:ℝ)^p)⁻¹)*‖x‖ := by
  have a := launch fit e prec x
  have b := (middle (prepared (2^w) x)).trans
    (mul_le_mul_of_nonneg_left (prepared_le _ (by positivity) x) hη)
  rw [along_prepared] at b
  have c := launch fit f prec ((compound (2^h) U).toEuclideanLin x)
  rw [norm_of_columns (compound_columns _ hU)] at c
  rw [sandwich,eval_append,eval_append,eval_reverse,
    ← (eval (run fit)).isometry.dist_eq,LinearIsometryEquiv.apply_symm_apply]
  refine (dist_triangle _ (eval G (tuples fit e (prepared (2^w) x))) _).trans ?_
  rw [(eval G).isometry.dist_eq]
  rw [dist_comm] at c
  have d := (dist_triangle _ _ _).trans (add_le_add b c)
  exact (add_le_add a d).trans (by linarith only)

end Fourier.CliffordT.Antisym
