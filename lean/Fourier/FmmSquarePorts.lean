import Fourier.FmmSquareBatch

/-!
# Three disjoint bands of star dummy labels

The first N labels carry the original inert exterior letters.
The second and third bands are the failure outputs of the
post- and pre-rotations respectively. Padding here is linear
in the public mode capacity, independent of the exterior degree.
-/

noncomputable section
open scoped Matrix
namespace Fourier.Fmm.Square.Pulse
open Exterior.Padding CliffordT.Antisym
variable {Ω I J : Type} [DecidableEq Ω] [Fintype Ω] [Fintype I] [Fintype J]

def atLabel (f : I → Ω) : Matrix Ω I ℂ := Matrix.of fun y x => if y = f x then 1 else 0

omit [Fintype J] [Fintype I] in
theorem read (f : I → Ω) (A : Matrix Ω J ℂ) (i : I) (j : J) :
    ((atLabel f)ᴴ * A) i j = A (f i) j := by
  simp [Matrix.mul_apply,atLabel,apply_ite star]

omit [Fintype J] [Fintype I] in
theorem write (g : J → Ω) (A : Matrix I Ω ℂ) (i : I) (j : J) :
    (A * atLabel g) i j = A i (g j) := by
  simp [Matrix.mul_apply,atLabel]

omit [Fintype I] in
theorem isometry [DecidableEq I] (f : I → Ω) (inj : Function.Injective f) :
    (atLabel f)ᴴ * atLabel f = 1 := by
  ext i j
  rw [read]
  simp only [Matrix.one_apply,atLabel,Matrix.of_apply,inj.eq_iff]

omit [Fintype I] [Fintype J] in
theorem apart (f : I → Ω) (g : J → Ω) (ne : ∀ i j, f i ≠ g j) :
    (atLabel f)ᴴ * atLabel g = 0 := by
  ext i j
  rw [read,atLabel,Matrix.of_apply,if_neg (ne i j),Matrix.zero_apply]

variable {N : ℕ} {I : Type} [Fintype I] [LinearOrder I]

abbrev Hall (N : ℕ) (I : Type) := Alphabet (N+N+N) (Option I)

def main (N : ℕ) (i : I) : Hall N I := real _ (some i)
def idle (I : Type) (j : Fin N) : Hall N I := toLex (.inl ((j.castAdd N).castAdd N))
def row (cap : Fintype.card I ≤ N) (i : I) : Hall N I :=
  toLex (.inl (((CliffordT.Antisym.rank i).castLE cap).natAdd N |>.castAdd N))
def col (cap : Fintype.card I ≤ N) (i : I) : Hall N I :=
  toLex (.inl (((CliffordT.Antisym.rank i).castLE cap).natAdd (N+N)))

def E (N : ℕ) (I : Type) [LinearOrder I] : Matrix (Hall N I) I ℂ := atLabel (main N)
def L (N : ℕ) (I : Type) [LinearOrder I] : Matrix (Hall N I) (Fin N) ℂ := atLabel (idle I)

theorem E_iso : (E N I)ᴴ * E N I = 1 :=
  isometry _ (by intro i j; simp [main,real])

theorem L_iso : (L N I)ᴴ * L N I = 1 :=
  isometry _ (by intro i j; simp [idle])

theorem LE_zero : (L N I)ᴴ * E N I = 0 :=
  apart _ _ (by intros; simp [idle,main,real])

theorem reject_ne (cap : Fintype.card I ≤ N) (i j : I) : row cap i ≠ col cap j := by
  simp only [row,col,ne_eq,Equiv.apply_eq_iff_eq,Sum.inl.injEq]
  intro e
  have h := congrArg Fin.val e
  simp only [Fin.val_castAdd,Fin.val_natAdd,Fin.val_castLE] at h
  have := (CliffordT.Antisym.rank i).isLt
  omega

theorem extend_idle (A : Matrix (Option I) (Option I) ℂ) :
    extend (N+N+N) A * L N I = L N I := by
  ext w i
  rw [L,write]
  obtain ⟨k|j,rfl⟩ := toLex.surjective w <;>
    simp [idle,extend,atLabel,Matrix.one_apply]

def pair (f g : I → Ω) (a : I → ℝ) :=
  atLabel f * Matrix.diagonal (fun i => (a i:ℂ)) +
  atLabel g * Matrix.diagonal (fun i => ((Real.sqrt (1-a i^2):ℝ):ℂ))

omit [Fintype J] in
theorem pair_col (f g : I → Ω) (a : I → ℝ) (A : Matrix J Ω ℂ) (j : J) (i : I) :
    (A * pair f g a) j i = A j (f i) * a i +
      A j (g i) * ((Real.sqrt (1-a i^2):ℝ):ℂ) := by
  rw [pair,Matrix.mul_add,← Matrix.mul_assoc,← Matrix.mul_assoc,
    Matrix.add_apply,Matrix.mul_diagonal,Matrix.mul_diagonal,write,write]

omit [Fintype J] in
theorem pair_row (f g : I → Ω) (a : I → ℝ) (A : Matrix Ω J ℂ) (i : I) (j : J) :
    ((pair f g a)ᴴ * A) i j = (a i:ℂ) * A (f i) j +
      ((Real.sqrt (1-a i^2):ℝ):ℂ) * A (g i) j := by
  have h := congrArg star (pair_col f g a Aᴴ j i)
  rw [← Matrix.conjTranspose_apply,Matrix.conjTranspose_mul,Matrix.conjTranspose_conjTranspose] at h
  simpa [star_mul] using h

end Fourier.Fmm.Square.Pulse
