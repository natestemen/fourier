import Fourier.FmmSquareReflect

/-!
# Three simultaneous star calls for all occupied lanes

The same two phase masks serve the entire exterior power. All words
run on the full batch and may share lookup and arithmetic workspace.
The circuit depends only on the five supplied words. Its symbolic
reference can depend on the current geometry.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square.Pulse
open Exterior Exterior.Batch Exterior.Padding CliffordT
variable {Ω I T : Type} [Fintype Ω] [LinearOrder Ω] [Fintype I] [LinearOrder I]
    [Fintype T] {N k q : ℕ}

def seat (E : Matrix Ω I ℂ) (L : Matrix Ω (Fin N) ℂ) : Matrix Ω (Alphabet N I) ℂ :=
  (Matrix.fromCols L E).submatrix id ofLex

omit [LinearOrder I] [LinearOrder Ω] in
theorem seat_eq (E : Matrix Ω I ℂ) (L : Matrix Ω (Fin N) ℂ)
    (X : Matrix Ω Ω ℂ) (M : Matrix I I ℂ)
    (dummy : X * L = L) (body : X * E = E * M) :
    X * seat E L = seat E L * extend N M := by
  rw [seat,extend,Matrix.submatrix_mul_equiv,Matrix.fromCols_mul_fromBlocks]
  simp only [Matrix.mul_zero,Matrix.mul_one,add_zero,zero_add]
  have h := Matrix.submatrix_mul X (Matrix.fromCols L E) id id ofLex Function.bijective_id
  rw [Matrix.mul_fromCols,dummy,body] at h
  exact h.symm

omit [LinearOrder Ω] [Fintype I] in
theorem seat_iso (E : Matrix Ω I ℂ) (L : Matrix Ω (Fin N) ℂ)
    (he : Eᴴ * E = 1) (hl : Lᴴ * L = 1) (hx : Lᴴ * E = 0) :
    (seat E L)ᴴ * seat E L = 1 := by
  have hy : Eᴴ * L = 0 := by simpa using congrArg Matrix.conjTranspose hx
  rw [seat,Matrix.conjTranspose_submatrix,← Matrix.submatrix_mul _ _ _ _ _ Function.bijective_id,
    Matrix.conjTranspose_fromCols_eq_fromRows_conjTranspose,Matrix.fromRows_mul_fromCols,
    hl,hx,hy,he,Matrix.fromBlocks_one,Matrix.submatrix_one_equiv]

def triple (C Z W : Circuit q) := C ++ Z ++ reverse C ++ W ++ C

theorem triple_length (C Z W : Circuit q) :
    (triple C Z W).length = 3*C.length + Z.length + W.length := by
  simp only [triple,List.length_append,reverse_length]
  omega

variable {E : Matrix Ω I ℂ} {L : Matrix Ω (Fin N) ℂ} {B : Matrix Ω Ω ℂ}
    {M : Matrix I I ℂ} {J : Port T k q Ω} {S : Port T k q (Alphabet N I)}
    {C Z W : Circuit q} {η δ ε : ℝ}

theorem run (he : Eᴴ * E = 1) (hl : Lᴴ * L = 1) (hx : Lᴴ * E = 0)
    (hb : Bᴴ * B = 1) (hc : Runs J J C B η)
    (hz : Runs J J Z (mark E) δ) (hw : Runs J J W (phase E L) ε) :
    Runs J J (triple C Z W) (amplify B E L) (3*η+δ+ε) := by
  have left : B * Bᴴ = 1 := mul_eq_one_comm.mp hb
  have b := hc.back left
  have bi : (Bᴴ)ᴴ * Bᴴ = 1 := by rw [Matrix.conjTranspose_conjTranspose,left]
  have g := hw.thenDo hc (phase_iso _ _ he hl hx)
  have h := b.thenDo g bi
  have y := hz.thenDo h (mark_iso _ he)
  have j := hc.thenDo y hb
  simp only [triple,List.append_assoc,amplify,Matrix.mul_assoc] at j ⊢
  exact j.weaken (le_of_eq (by ring))

theorem restricted (he : Eᴴ * E = 1) (hl : Lᴴ * L = 1) (hx : Lᴴ * E = 0)
    (hb : Bᴴ * B = 1) (hlive : B * L = L)
    (hm : Mᴴ * M = 1) (half : Eᴴ * B * E + Eᴴ * B * E = M)
    (port : ∀ z, S z = J (action (seat E L) z))
    (hc : Runs J J C B η) (hz : Runs J J Z (mark E) δ) (hw : Runs J J W (phase E L) ε) :
    Runs S S (triple C Z W) (extend N M) (3*η+δ+ε) := by
  intro z
  have g := run he hl hx hb hc hz hw (action (seat E L) z)
  have t := seat_eq E L _ M (bypass B E L hb hl hx hlive) (live B E L M hb he hx hlive hm half)
  rw [← Batch.compose,t,Batch.compose,Batch.norm (seat_iso E L he hl hx)] at g
  rw [port,port]
  exact g

end Fourier.Fmm.Square.Pulse
