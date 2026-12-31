import Fourier.StaircaseSweepBundle

/-!
# The two outgoing words of a band pair

Thin outputs are coordinate vectors in the endpoint fibre. Hence the
adjoint thin analysis is a relabeling. The large rectangle contributes
a product of two chains of strip coefficients with no auxiliary prefix.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.Staircase.Sweep
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.Geometry.EndSpace
open RectangleSchedule.UnitGrid Contents Young Young.Cut.Panel Young.StripSeed Young.SignedInduction

variable {r q N : ℕ} {g : Geometry}
    (last : g.rank q = rowRank g r) (thin : ∀ a, g.capacity a ≤ 1)
    (z : g.Ends) (y : g.OpenOutput r q)

include last thin in
theorem represented :
    ∃ l : Label (g.rank q), (Extends z.1 l.2.1 ∧ Extends z.2 l.2.2) ∧
      endProfile (z,y) = Pi.single l 1 := by
  have unit := end_orthonormal (z,y) (z,y)
  rw [if_pos rfl] at unit
  obtain ⟨l,_,hl⟩ := Finset.exists_ne_zero_of_sum_ne_zero (unit.trans_ne one_ne_zero)
  have nz : endProfile (z,y) l ≠ 0 := right_ne_zero_of_mul hl
  obtain ⟨B,T,U⟩ := l
  obtain ⟨X,Z⟩ := Slice.end_based (z,y) _ nz
  let t := Slice.word last thin X Z
  have single : boundaryOutput (Pi.single (z,y) 1) = endProfile (z,y) := by
    funext i
    change ∑ a, (Pi.single (z,y) 1 : g.Ends × g.OpenOutput r q → ℂ) a * endProfile a i = _
    simp [Pi.single_apply]
  rw [← single,Slice.at_word last thin X Z] at nz
  have eq : t = y := by
    by_contra e
    exact nz (Pi.single_eq_of_ne (fun h => e (congrArg Prod.snd h)) _)
  exact ⟨_,⟨X,Z⟩,by rw [← eq];exact Slice.delta last thin X Z⟩

def rowChain (y : g.OpenOutput r q) (l : Label N) :=
  g.rowWave (fun i => ((g.lastSeam r q).symm y).shape (r-i+q)) r l.2.1
def colChain (y : g.OpenOutput r q) (l : Label N) :=
  g.colWave ((g.lastSeam r q).symm y).shape q l.2.2

private theorem included {A : Shape N} {D : YoungDiagram} {X : Tableau A} {T : Fill D}
    (h : Extends T X) (lo : D.card ≤ N) : origin (singleRoot T) X D.card = 1 := by
  rw [origin_eq _ _ lo,take_eq X lo T h,singleRoot_eq,if_pos rfl]

theorem raw_output (l : Label (g.rank q)) (a : Extends z.1 l.2.1) (b : Extends z.2 l.2.2) :
    endProfile (z,y) l = rowChain y l * colChain y l := by
  have tip := ((g.lastSeam r q).symm y).end_shape _ (le_refl (r+q))
  have left := g.rank_mono (Nat.zero_le q)
  have right : g.right.card ≤ g.rank q :=
    (rowRank_mono g (Nat.zero_le r)).trans_eq (Slice.balance y).symm
  unfold endProfile openFinish rootedSeam rooted rowChain colChain
  simp only [Nat.sub_zero,tip,included a right,included b left,mul_one]

theorem expand_raw (e : g.rank q = N) (l : Label N)
    (a : Extends z.1 l.2.1) (b : Extends z.2 l.2.2) (f : g.OpenOutput r q → ℂ) :
    (Slice.moveLabel e.symm).symm (boundaryOutput (Slice.pin z f)) l =
      ∑ c, f c * (rowChain c l * colChain c l) := by
  subst N
  change ∑ a, Slice.pin z f a * endProfile a l = _
  rw [Fintype.sum_prod_type,Fintype.sum_eq_single z]
  · refine Finset.sum_congr rfl fun c _ => ?_
    rw [raw_output _ _ _ a b]
    simp [Slice.pin]
  · intro z' ne
    simp [Slice.pin,ne]

end Fourier.Staircase.Sweep
