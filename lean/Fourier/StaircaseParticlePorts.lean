import Fourier.StaircaseParticleMask

/-!
# Matching the particle ports to the signed transfer

Both interfaces are checked on the raw bit strings. In a live slot the
source and destination labels are embedded into the common signal
alphabet. Dummy labels and the bank of sorted seeds are unchanged.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Particle
open FiniteExterior CliffordT CliffordT.Antisym
open Exterior Exterior.Batch Exterior.Padding
open Fmm.Square.Pulse (atLabel)

variable {m k q N : ℕ} {X Y Ω : Type} [Fintype X] [Fintype Y] [Fintype Ω]
    [LinearOrder X] [LinearOrder Y] [LinearOrder Ω]

def useLive (f : Y ↪ Ω) (x : Alphabet N Y) : Alphabet N Ω :=
  toLex (Sum.map id f (ofLex x))

omit [Fintype Y] [Fintype Ω] [LinearOrder Y] in
theorem extend_at (N : ℕ) (f : Y ↪ Ω) :
    extend N (atLabel f) = atLabel (useLive (N := N) f) := by
  ext i j
  obtain ⟨a|a,rfl⟩ := toLex.surjective i <;> obtain ⟨b|b,rfl⟩ := toLex.surjective j <;>
    simp [atLabel,extend,useLive,Matrix.one_apply]

omit [Fintype Y] [Fintype Ω] [LinearOrder Y] in
theorem tensor_at (f : Y → Ω) (x : Fin k → Y) (y : Fin k → Ω) :
    tensor k (atLabel f) y x = if y = f ∘ x then 1 else 0 := by
  by_cases e : y = f ∘ x
  · subst y
    simp [tensor,atLabel]
  · rw [if_neg e]
    obtain ⟨i,ne⟩ := Function.ne_iff.mp e
    exact Finset.prod_eq_zero (Finset.mem_univ i) (by simp [atLabel] at ne ⊢; exact ne)

abbrev Seeds (a : Plan) := Basis (Codeword (Antisym.bits a)) (2^a.height)
abbrev Signals (a : Plan) (Ω : Type) := Seeds a ×
  (Fin (2^a.height) → Alphabet (2^a.height) Ω)

variable (a : Plan) (fit : Boolean.Arithmetic.Transfer.wires a.height (Antisym.bits a) ≤ q)
    (space : m ≤ q) (b : Signals a Ω ↪ Bits m) (cap : Fintype.card Y ≤ a.K)
    (f : Y ↪ Ω)

/-- Equality of the two concrete bit layouts at an interface. -/
def Aligned : Prop :=
  ∀ t x, Source.pad fit (image (labels a cap) a.height (t,x)) =
    Source.pad space (b (t,useLive f ∘ x))

theorem aligned_port (h : Aligned a fit space b cap f) (z : Exterior.Space (Bundle a Y)) :
    tuples fit (labels a cap) z =
      Code.encode (tapeCode space b) (action (extend (2^a.height) (atLabel f)) z) := by
  let i := tapeCode fit (image (labels a cap) a.height)
  have input : tuples fit (labels a cap) z = Code.encode i z := by
    rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr z]
    simp only [map_sum,map_smul,Code.basis]
    apply Finset.sum_congr rfl
    intro j _
    congr 1
    change Source.embed fit (Code.encode _ _) = _
    rw [Code.basis,Source.embed_basis]
    rfl
  rw [input,extend_at]
  apply from_columns (eval [])
  intro t x
  simp only [tensor_at,ite_smul,zero_smul,one_smul,Finset.sum_ite_eq',
    Finset.mem_univ,if_true,eval_nil]
  exact congrArg ket (h t x)

variable (G : Fmm.Geometry a.d X Y)

/-- A clean column specifies one occupied source, with explicit
descriptor, both labels and all flag values at the other end. -/
structure Model where
  input : Y ↪ Ω
  output : X ↪ Ω
  signals : (Fin a.J × Fmm.Signal X Y) ↪ Ω
  right : Op Ω
  left : Op Ω
  right_iso : rightᴴ * right = 1
  left_iso : leftᴴ * left = 1
  right_columns : right * atLabel input = atLabel signals * Fmm.uniform a G.right
  left_columns : left * atLabel output = atLabel signals * Fmm.uniform a G.left

theorem Model.cross (d : Model (Ω := Ω) a G) :
    (d.left * atLabel d.output)ᴴ * (d.right * atLabel d.input) =
      (Real.sin (Fmm.angle a) : ℂ) • G.matrix := by
  rw [d.left_columns,d.right_columns,Matrix.conjTranspose_mul,Matrix.mul_assoc,
    ← Matrix.mul_assoc (atLabel d.signals)ᴴ,Fmm.Square.Pulse.isometry _ d.signals.injective,
    Matrix.one_mul]
  ext i j
  rw [Fmm.uniform_mul,Matrix.smul_apply]
  simp only [G.packet_overlap,Finset.sum_ite_eq,Finset.mem_univ,if_true,
    Fmm.Geometry.matrix,Matrix.of_apply,smul_eq_mul,← Complex.ofReal_mul]
  unfold Fmm.scale
  have := Fmm.J_pos a
  congr 1
  field_simp

end Fourier.Staircase.Particle
