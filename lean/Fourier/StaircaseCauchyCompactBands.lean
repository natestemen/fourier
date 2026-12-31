import Fourier.StaircaseCauchyCompactCharge
import Fourier.StaircaseCauchyCompactPair

/-!
# One array of all live fields

Every address has four lane words and one signed pole. Only these
fields enter the alignment network. The zero work area of the
mass circuit is handled separately in the final output wiring.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
open Particle.Tagged (guarded)
open Fmm.Shared
namespace Compact

abbrev Field (a : Plan) :=
  (Bool × Bool × Fin (Antisym.bits a)) ⊕ Fin (Raw.size (guarded a))

def breadth (a : Plan) := 2*(2*Antisym.bits a) + Raw.size (guarded a)

def fields (a : Plan) : Field a ≃ Fin (breadth a) :=
  (Equiv.sumCongr ((Equiv.prodCongr finTwoEquiv.symm
    ((Equiv.prodCongr finTwoEquiv.symm (Equiv.refl _)).trans finProdFinEquiv)).trans
      finProdFinEquiv) (Equiv.refl _)).trans finSumFinEquiv

def formula (a : Plan) (high : Bool) (j : ℕ) : Field a → Cell a
  | .inl (right,diff,b) => rankField a high right diff j b
  | .inr b => massField a high j b

def base (a : Plan) : Sheet (bits a) (Bands (Deck.slots a) (Field a)) :=
  let i := position a false ⟨0,a.positive⟩ (Fin.last a.d)
  (Sheet.start i).step (Barrel.bothBands (fields a) (Deck.slots a))
    (fun p => formula a p.1 p.2.1 p.2.2)

def assemble (a : Plan) := Barrel.join (base a) (fields a) (header a)

theorem base_cost (a : Plan) : (base a).size ≤ 2+2*(Deck.slots a*breadth a)*4 := by
  apply Sheet.step_cost _ _ _ 4
  rintro ⟨high,i,⟨right,diff,b⟩|b⟩
  · exact rankField_cost _ _ _ _ _ _
  · exact (massField_cost a high i b).trans (by decide)

theorem assemble_cost (a : Plan) :
    (assemble a).size ≤ 2 + (9+6*a.f)*(Deck.slots a*breadth a) := by
  apply (Barrel.join_cost _ _ _).trans
  linarith only [base_cost a]

def merge (n : ℕ) (v : Bool → ℕ → Bool) (i : ℕ) :=
  v false i ^^ (if n ≤ i then v true (i-n) else false)

theorem merge_low {n i : ℕ} (v : Bool → ℕ → Bool) (lt : i < n) :
    merge n v i = v false i := by simp [merge,lt.not_ge]

theorem merge_high {n i : ℕ} (v : Bool → ℕ → Bool) (off : v false (n+i) = false) :
    merge n v (n+i) = v true i := by simp [merge,off]

theorem merge_off {n i : ℕ} (v : Bool → ℕ → Bool) (off : v false i = false)
    (off' : v true (i-n) = false) : merge n v i = false := by simp [merge,off,off']

def rawIndex (a : Plan) (i : Fin (2^Shared.height (guarded a))) : Fin (Deck.slots a) :=
  i.castLE (Nat.pow_le_pow_right (by decide) (Nat.le_succ _))

variable {a : Plan}

def rankData (x : Bits (bits a)) : Deck.Contents a :=
  fun right diff i b => (assemble a).read x (i,.inl (right,diff,b))

def massData (x : Bits (bits a)) (i : Fin (2^Shared.height (guarded a))) :
    Bits (Raw.size (guarded a)) := fun b => (assemble a).read x (rawIndex a i,.inr b)

theorem base_read (x : Bits (bits a)) (u : Bool) (i : Fin (Deck.slots a)) (j : Field a) :
    (base a).read x (u,i,j) = (formula a u i j).eval x := by
  rw [base,Sheet.step_read,Sheet.start_read]

variable {a : Plan} {X Y : Type} [Fintype X] [Fintype Y] [LinearOrder X] [LinearOrder Y]
    (S : Strict a X Y)

theorem assembled (i : Fin (Deck.slots a)) (j : Field a) :
    (assemble a).read (input S) (i,j) =
      merge (Fintype.card X) (fun b k => (formula a b k j).eval (input S)) i := by
  rw [assemble,Barrel.join_read,count,base_read,base_read]
  rfl

theorem rank_read (right diff : Bool) (i : Fin (Deck.slots a)) (b : Fin (Antisym.bits a)) :
    rankData (input S) right diff i b = merge (Fintype.card X)
      (fun high k => (rankField a high right diff k b).eval (input S)) i :=
  assembled S i (.inl (right,diff,b))

theorem mass_read (i : Fin (2^Shared.height (guarded a))) (b : Fin (Raw.size (guarded a))) :
    massData (input S) i b = merge (Fintype.card X)
      (fun high k => (massField a high k b).eval (input S)) i :=
  assembled S (rawIndex a i) (.inr b)

end Compact
end Fourier.Staircase.Cauchy
