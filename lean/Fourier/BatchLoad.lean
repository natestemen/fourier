import Fourier.BatchCoin
import Fourier.BooleanLoader

/-!
# Exact loading and unloading beneath a common rotation tape

Each lookup is used once forward and once backward. Its action is
needed only from the blank code to the loaded code, including when
the control register is entangled with the rest of the input.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Exterior.Batch
open CliffordT CliffordT.Rotation
variable {m k : ℕ} {A : Type} (r : ℕ)

def extra (m r : ℕ) : m ≤ m+r+1 := by omega

def raised (I : A ↪ Bits m) : A ↪ Bits (m+r+1) :=
  I.trans ⟨Source.pad (extra m r),Source.pad_inj _⟩

theorem zeros (x : Bits m) :
    Source.pad (extra m r) x = join (fresh r x) (fun _ => false) := by
  funext i
  cases i using Fin.lastCases with
  | last =>
    rw [join_last,Source.pad_outside _ _ _ (by simp)]
  | cast j =>
    rw [join_old]
    rfl

theorem raised_ket (I : A ↪ Bits m) (x : A) :
    ket (raised r I x) = Digit.ket r (I x) false := by
  change ket (Source.pad (extra m r) (I x)) = _
  rw [zeros,ket,EuclideanSpace.basisFun_apply]
  rfl

def lift (G : Circuit m) := place (Source.wires (extra m r)) G

theorem load {I J : A ↪ Bits m} (G : Circuit m)
    (h : ∀ x, eval G (ket (I x)) = ket (J x)) (x : A) :
    eval (lift r G) (ket (raised r I x)) = ket (raised r J x) := by
  change eval (place (Source.wires (extra m r)) G) (ket (Source.pad (extra m r) (I x))) = ket (Source.pad (extra m r) (J x))
  rw [ket,ket,← Source.embed_basis,← Source.embed_basis,Source.run]
  exact congrArg (Source.embed _) (h x)

variable [Fintype A]

theorem coded {I J : A ↪ Bits m} {G : Circuit m}
    (h : ∀ x, eval G (ket (I x)) = ket (J x)) (z : Space A) :
    eval G (Code.encode I z) = Code.encode J z := by
  rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
  simp only [map_sum,map_smul,Code.basis]
  exact Finset.sum_congr rfl fun i _ => congrArg (_ • ·) (h i)

def surround (G : Circuit m) (H : Circuit (m+r+1)) :=
  lift r G ++ H ++ reverse (lift r G)

theorem surround_length (G : Circuit m) (H : Circuit (m+r+1)) :
    (surround r G H).length = 2*G.length + H.length := by
  rw [surround,List.length_append,List.length_append,reverse_length,lift,place_length]
  omega

theorem through {I J : A ↪ Bits m} {G : Circuit m} {H : Circuit (m+r+1)}
    (h : ∀ x, eval G (ket (I x)) = ket (J x)) (x y : Space A) :
    dist (eval (surround r G H) (Code.encode (raised r I) x)) (Code.encode (raised r I) y) =
      dist (eval H (Code.encode (raised r J) x)) (Code.encode (raised r J) y) := by
  rw [surround,eval_append,eval_append,eval_reverse,← (eval (lift r G)).isometry.dist_eq,
    LinearIsometryEquiv.apply_symm_apply,coded (load r G h),coded (load r G h)]

end Fourier.Exterior.Batch
