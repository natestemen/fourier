import Fourier.StaircaseCauchyMixed

/-!
# Compact geometry on the public register of a signed cell

The header is the number of row labels. Row and ordinary column
coordinates follow in two independent rank-ordered arrays. Each
coordinate is little-endian with a final presence bit. Padding is
zero. The distinguished star is implicit, immediately after the
ordinary columns.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact

def bits (a : Plan) := a.f + 2*(a.K*(a.d+1))
abbrev Fields (a : Plan) := Bool × Fin a.K × Fin (a.d+1)
def index (a : Plan) : Fields a ≃ Fin (2*(a.K*(a.d+1))) :=
  (Equiv.prodCongr finTwoEquiv.symm finProdFinEquiv).trans finProdFinEquiv

def header (a : Plan) (i : Fin a.f) : Fin (bits a) := i.castAdd _
def position (a : Plan) (right : Bool) (j : Fin a.K) (i : Fin (a.d+1)) :
    Fin (bits a) := Fin.natAdd a.f (index a (right,j,i))

def rank {I : Type} [Fintype I] [LinearOrder I] (i : I) : ℕ :=
  (Particle.Tagged.indices rfl i).val

def line {I : Type} [Fintype I] [LinearOrder I] (d : ℕ) (v : I → ℕ)
    (j : ℕ) : Bits (d+1) :=
  if h : j < Fintype.card I then
    Rect.code d (v ((Particle.Tagged.indices rfl).symm ⟨j,h⟩)) true
  else fun _ => false

theorem line_at {I : Type} [Fintype I] [LinearOrder I] (d : ℕ) (v : I → ℕ) (i : I) :
    line d v (rank i) = Rect.code d (v i) true := by
  simp only [line,rank,dif_pos (Particle.Tagged.indices rfl i).isLt,
    Fin.eta,Equiv.symm_apply_apply]

theorem line_off {I : Type} [Fintype I] [LinearOrder I] (d : ℕ) (v : I → ℕ)
    {j : ℕ} (off : Fintype.card I ≤ j) :
    line d v j = fun _ => false := by rw [line,dif_neg off.not_gt]

theorem present {I : Type} [Fintype I] [LinearOrder I] (d : ℕ) (v : I → ℕ)
    (j : ℕ) : line d v j (Fin.last d) = decide (j < Fintype.card I) := by
  by_cases h : j < Fintype.card I <;> simp [line,h,Rect.code]

theorem rank_below {I : Type} [Fintype I] [LinearOrder I] (i : I) :
    rank i < Fintype.card I := (Particle.Tagged.indices rfl i).isLt

theorem rank_surjective {I : Type} [Fintype I] [LinearOrder I] {k : ℕ}
    (h : k < Fintype.card I) : ∃ i : I, rank i = k := by
  obtain ⟨i,e⟩ := (Particle.Tagged.indices (X := I) rfl).surjective ⟨_,h⟩
  exact ⟨i,congrArg Fin.val e⟩

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

def table (right : Bool) (j : ℕ) : Bits (a.d+1) :=
  if right then line a.d S.y j else line a.d S.x j

def input : Bits (bits a) :=
  Fin.append (Digit.binary a.f (Fintype.card X))
    ((fun t : Fields a => table S t.1 t.2.1 t.2.2) ∘ (index a).symm)

theorem header_at (i : Fin a.f) :
    input S (header a i) = Digit.binary a.f (Fintype.card X) i :=
  Fin.append_left _ _ _

theorem count : Boolean.Compare.value (input S ∘ header a) = Fintype.card X := by
  have e : input S ∘ header a = Digit.binary a.f (Fintype.card X) := funext (header_at S)
  rw [e]
  exact Digit.binary_value _ _ ((Nat.lt_succ_of_le S.cap).trans_le
    (Layout.ceilLog_cover (a.K+1)))

theorem read (right : Bool) (j : Fin a.K) (i : Fin (a.d+1)) :
    input S (position a right j i) = table S right j i := by
  simp [input,position]

theorem row (x : X) :
    input S ∘ position a false ⟨rank x,(rank_below x).trans_le S.cap⟩ =
      Rect.code a.d (S.x x) true := by
  funext i
  rw [Function.comp_apply,read,table,if_neg (by decide)]
  exact congrFun (line_at a.d S.x x) i

theorem column (y : Y) :
    input S ∘ position a true ⟨rank y,(rank_below y).trans_le
      (show Fintype.card Y ≤ a.K by have := S.card; have := S.cap; omega)⟩ =
      Rect.code a.d (S.y y) true := by
  funext i
  rw [Function.comp_apply,read,table,if_pos rfl]
  exact congrFun (line_at a.d S.y y) i

theorem padding (right : Bool) {j : ℕ} (off : a.K ≤ j) :
    table S right j = fun _ => false := by
  cases right
  · exact line_off _ _ (S.cap.trans off)
  · exact line_off _ _ (by have := S.card; have := S.cap; omega)

theorem bits_bound (a : Plan) : bits a ≤ 3*a.K*a.D := by
  have h := Nat.mul_le_mul_left a.K a.depth
  have hf := a.width_bound.trans (Nat.le_mul_of_pos_left _ a.positive)
  unfold bits
  linarith only [h,hf]

open DiagramWindow
def signed {R T : YoungDiagram} (c : Compatible R T) (w : (window c).Placement a) :=
  input (Deck.geometry c w)

end Compact
end Fourier.Staircase.Cauchy
