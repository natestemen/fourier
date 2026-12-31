import Fourier.StaircaseExchangeRibbonEvent
import Fourier.StaircaseExchangeRate

/-!
# An ordinary fragment from explicit midpoint checks

All directions, lengths and occupations share a single emitted list.
The two classical relabeling costs include both reversals, the two
integer parity evaluations and every phase gate.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.Hardware
open CliffordT Staircase.Cauchy FiniteExterior Primary

variable {ι : Type} [Fintype ι] {N p r t k : ℕ} {a : Plan}

def Split (a : Plan) (A B : Signed (dualSize a+t)) (tags : ι ↪ Bits t)
    (U V : Point N (dualSize a+t)) : Prop :=
  ∀ ψ, ∃ l r : ι → State (dualSize a+t),
    U.view ψ = ∑ i, l i ∧ V.view ψ = ∑ i, r i ∧
      ∀ i, Encounter a A B (tags i) (l i) (r i)

namespace Split
variable {A B : Signed (dualSize a+t)} {tags : ι ↪ Bits t}
    {U V : Point N (dualSize a+t)} (e : Split a A B tags U V) (L : Synthesis.Routine)

include e in
theorem clean_on (G : Circuit (dualSize a)) (δ : ℝ) (nn : 0 ≤ δ)
    (acts : ∀ {u v}, Meeting L a u v → dist (eval G u) v ≤ δ*‖u‖) (ψ : Logical N) :
    dist (eval (framed t G A.program B.program) (U.view ψ)) (V.view ψ) ≤ δ * ‖ψ‖ := by
  obtain ⟨l,r,x,y,h⟩ := e ψ
  rw [← U.view.norm_map ψ,x,y]
  exact Encounter.simultaneous L tags G δ nn acts l r h

include e in
theorem ready (ψ : Logical N) :
    ∃ x y : ι → State (dualSize a), (∀ i, Meeting L a (x i) (y i)) ∧
      eval A.program (U.view ψ) = pack tags x ∧ eval B.program (V.view ψ) = pack tags y := by
  obtain ⟨l,r,s,f,h⟩ := e ψ
  choose u v act left right using fun i => Encounter.meeting L (h i)
  refine ⟨u,v,act,?_,?_⟩
  · rw [s,map_sum]; exact Finset.sum_congr rfl fun i _ => left i
  · rw [f,map_sum]; exact Finset.sum_congr rfl fun i _ => right i

include e in
theorem images : Nonempty (Images U V A.program B.program tags (Meeting L a) 0) := by
  choose x y act first last using ready e L
  refine ⟨⟨x,y,act,?_,?_,?_⟩⟩
  · intro ψ
    rw [← first ψ,LinearIsometryEquiv.norm_map,U.view.norm_map]
  · intro ψ
    rw [first ψ,dist_self,zero_mul]
  · intro ψ
    rw [last ψ,dist_self,zero_mul]

include e in
theorem fragment {P : Machine.Program} {req : Requests N (dualSize a+t)}
    (bound : tol a.r+tol a.r ≤ tol (localBits N p r))
    (run : Machine.Run P U.pc V.pc
      ((framed t (Signal.double (Deck.physical L (enough a)))
        A.program B.program).map Machine.token) k) :
    Budget.Fragment P req p r U V []
      (framed t (Signal.double (Deck.physical L (enough a))) A.program B.program) 1 k 0 :=
  Meeting.fragment L (images e L).some le_rfl
    (by simpa only [zero_add,add_zero] using bound) run

end Split

def Signed.price {n : ℕ} (S : Signed n) := 30*S.size + S.source + S.target + 3

variable {b m j u : ℕ} (L : Synthesis.Routine)

theorem ribbon_gates (big : M ≤ b) (wide : b ≤ m) (dense : m^3 < b^8)
    (cap : b ≤ N) (poly : r ≤ (N+1)^j)
    (A B : Signed (dualSize (plan N p r b m)+t))
    (ports : A.price+B.price ≤ cutWidth b m*(u*(sizeBits N+p)^7)) :
    (framed t (Signal.double (Deck.physical L (enough (plan N p r b m))))
      A.program B.program).length ≤ cutWidth b m*(ordinaryPrice L j u*(sizeBits N+p)^7) :=
  ordinary_gates L big wide dense cap poly A.program B.program
    ((Nat.add_le_add A.gates B.gates).trans ports)

theorem ribbon_error :
    tol (plan N p r b m).r + tol (plan N p r b m).r ≤ tol (localBits N p r) := by
  simpa only [zero_add,add_zero] using
    quarters (N := N) (p := p) (r := r) (b := b) (m := m) 0 (tol_nonneg _)

end Fourier.Staircase.Exchange.Hardware
