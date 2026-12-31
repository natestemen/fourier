import Fourier.StaircaseCauchyRunJob

/-!
# A strip update as signed endpoint records

Increasing every row in [l,h) by w contributes +w at height h and
−w at height l. Reversing the edge negates both charges. The tape
stores signed changes as residues modulo the coordinate word size.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Staircase.Cauchy
open CliffordT FiniteExterior Exterior Exterior.Batch Fmm Fmm.Rect Fmm.LaunchCost
namespace Cuts
open CliffordT.Boolean CliffordT.Boolean.Arithmetic
namespace Runs
open Rows (Room)
open DiagramWindow
namespace Move

structure Interval where
  lo : ℕ
  hi : ℕ
  width : ℕ

abbrev Edges (a : Plan) := Fin a.K → Interval

def changed (e : Interval) (j : ℕ) :=
  if e.lo ≤ j ∧ j < e.hi then e.width else 0

structure Grows (a : Plan) (D E : YoungDiagram) (F : Edges a) : Prop where
  small : ∀ i, (F i).lo ≤ (F i).hi ∧ (F i).hi < 2^a.d
  card : D.card ≤ E.card
  rows : ∀ j, E.rowLen j = D.rowLen j + ∑ i, changed (F i) j

abbrev Changes (a : Plan) := Fin (2*a.K) → Run

def edge (a : Plan) (reverse : Bool) (e : Interval) (low : Bool) : Run :=
  ⟨if low then e.lo else e.hi, if low = reverse then e.width % 2^a.d
    else (2^a.d-(e.width%2^a.d))%2^a.d⟩

def changes (a : Plan) (F : Edges a) (reverse : Bool) : Changes a :=
  (fun p : Bool × Fin a.K => edge a reverse (F p.2) p.1) ∘ (index a).symm

def above {n : ℕ} (C : Fin n → Run) (j : ℕ) :=
  ∑ i, if j < (C i).height then (C i).width else 0

structure Delta (a : Plan) (D E : YoungDiagram) (P : Changes a) : Prop where
  small : ∀ i, (P i).height < 2^a.d ∧ (P i).width < 2^a.d
  rows : ∀ j, D.rowLen j + above P j ≡ E.rowLen j [MOD 2^a.d]

theorem cancel (M x : ℕ) (p : 0 < M) :
    let neg := (M-(x%M))%M
    (x%M + neg) ≡ 0 [MOD M] := by
  dsimp only
  have u := Nat.mod_lt x p
  unfold Nat.ModEq
  rw [Nat.add_mod_mod,Nat.add_sub_of_le u.le,Nat.mod_self,Nat.zero_mod]

theorem local_eq (a : Plan) (e : Interval) (j : ℕ) (le : e.lo ≤ e.hi) (r : Bool) :
    (if r then changed e j else 0) +
      ((if j < (edge a r e false).height then (edge a r e false).width else 0) +
       (if j < (edge a r e true).height then (edge a r e true).width else 0)) ≡
         (if r then 0 else changed e j) [MOD 2^a.d] := by
  have eq := cancel (2^a.d) e.width (Nat.two_pow_pos _)
  have e1 : e.width % 2^a.d ≡ e.width [MOD 2^a.d] := by simp [Nat.ModEq]
  have e2 := (e1.symm.add (Nat.ModEq.refl _)).trans eq
  by_cases x : j < e.lo
  · have y := x.trans_le le
    cases r <;> simp [edge,changed,x,y,x.not_ge,add_comm,Nat.ModEq] at *
    all_goals exact eq
  · by_cases y : j < e.hi
    · cases r <;> simp only [edge,changed,y,x,not_lt.mp x,↓reduceIte,Bool.false_eq_true,
        Bool.true_eq_false,zero_add,add_zero,and_self] <;> first | exact e1 | exact e2
    · cases r <;> simp [edge,changed,x,y,Nat.ModEq]

theorem from_intervals {a : Plan} {D E : YoungDiagram} {F : Edges a}
    (g : Grows a D E F) (r : Bool) :
    Delta a (if r then E else D) (if r then D else E) (changes a F r) where
  small i := by
    obtain ⟨⟨b,k⟩,rfl⟩ := (index a).surjective i
    have e := g.small k
    simp only [changes,Function.comp_apply,Equiv.symm_apply_apply,edge]
    constructor
    · split <;> omega
    · split <;> exact Nat.mod_lt _ (Nat.two_pow_pos _)
  rows j := by
    have sum : (∑ i, (if r then changed (F i) j else 0)) + above (changes a F r) j ≡
        ∑ i, (if r then 0 else changed (F i) j) [MOD 2^a.d] := by
      rw [above,← Equiv.sum_comp (index a)]
      simp only [Fintype.sum_prod_type,Fintype.sum_bool,changes,Function.comp_apply,
        Equiv.symm_apply_apply]
      rw [add_comm (∑ _ : Fin a.K, _) (∑ _ : Fin a.K, _)]
      rw [← Finset.sum_add_distrib,← Finset.sum_add_distrib]
      unfold Nat.ModEq
      rw [Finset.sum_nat_mod,Finset.sum_nat_mod (f := fun i => if r then 0 else changed (F i) j)]
      exact congrArg (· % _) (Finset.sum_congr rfl fun i _ => local_eq a _ j (g.small i).1 r)
    cases r
    · simp only [Bool.false_eq_true,↓reduceIte,Finset.sum_const_zero,zero_add] at sum ⊢
      rw [g.rows]
      exact (Nat.ModEq.refl _).add sum
    · simp only [↓reduceIte,Finset.sum_const_zero] at sum ⊢
      rw [g.rows,add_assoc]
      simpa using (Nat.ModEq.refl (D.rowLen j)).add sum

end Move
end Runs
end Cuts
end Fourier.Staircase.Cauchy
