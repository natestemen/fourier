import Fourier.SliceWord

/-!
# The actual output coordinates of a singleton slice

For zero- and one-box edges the extension path has coefficient one.
The converse follows from orthonormality, including when the end
registers are superposed. No counting argument assumes a full basis
on the ambient tableau space.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid.Slice
open Young Young.Cut.Panel Young.StripSeed Young.SignedInduction Contents Geometry Edge
open Geometry.EndSpace DiagramWindow Strip

variable {n r q i : ℕ} {g : Geometry} {B : Shape n} {T : Fill g.right} {U : Fill g.left}

theorem literal (thin : ∀ e, g.capacity e ≤ 1) {F : ℕ → YoungDiagram}
    (X : Tableau B) (D : Profile g r B F)
    (trace : ∀ i ≤ r, path X (rowRank g i) = F i) :
    g.rowWave F r X = 1 := by
  have tip : B.val = F r := D.tip.symm
  induction r generalizing n with
  | zero => rw [rowWave,if_pos tip]
  | succ r ih =>
    have eq : n = (F r).card + g.capacity (row r) := by
      rw [← B.property,tip,D.sizes _ le_rfl,D.sizes _ (by omega),rowRank]
    have low : (F r).card ≤ n := by omega
    let S := take X low
    have prev : S.1.val = F r := by
      change (take X low).1.val = _
      rw [← path_at X low]
      rw [D.sizes _ (by omega),trace _ (by omega)]
    have V : Valid (g.sign (row r)) S.1.val B.val := by
      rw [prev,tip];exact D.steps _ (Nat.lt_succ_self _)
    have D' : Profile g r S.1 F := ⟨D.base,prev.symm,fun i hi => D.sizes i (by omega),
      fun i hi => D.steps i (by omega)⟩
    have read (i : ℕ) (hi : i ≤ r) : path S.2 (rowRank g i) = F i := by
      have bound : rowRank g i ≤ (F r).card := by
        rw [D.sizes r (by omega)];exact rowRank_mono g hi
      rw [path_at _ bound,← trace i (by omega),path_at X (bound.trans low)]
      exact congrArg (fun w : Young.SignedInduction.Path (rowRank g i) => w.1.val)
        (RowPath.take_take X bound low)
    rw [rowWave,if_pos tip,dif_pos low]
    change g.rowWave F r S.2 * rowAtom (g.sign (row r)) S.2 X = 1
    rw [ih S.2 D' read prev,
      rowAtom_eq _ _ V eq,small_vector V eq (thin _) _ _,
      if_pos (take_extends X low),Complex.ofReal_one,one_mul]

theorem read_amp (last : n = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
    {X : Tableau B} (hx : Extends T X) :
    g.chainAmp (readPath g X) r (singleRoot T) X = 1 := by
  have d := reading last thin hx
  have low : g.right.card ≤ n :=
    (rowRank_mono g (Nat.zero_le r)).trans_eq last.symm
  rw [chainAmp,literal thin X d (fun _ _ => rfl),d.base,origin_eq _ _ low,
    take_eq X low T hx,singleRoot_eq,if_pos rfl,mul_one]

variable (last : g.rank q = rowRank g r) (thin : ∀ e, g.capacity e ≤ 1)
  {A : Shape (g.rank q)} {X Z : Tableau A} (hx : Extends T X) (hz : Extends U Z)

theorem delta :
    endProfile ((T,U),word last thin hx hz) = Pi.single (⟨A,X,Z⟩ : Label (g.rank q)) 1 := by
  let F := reading last thin hx
  let G := reading (g := vertical g) (vertical_rank g q).symm (vertical_thin thin) hz
  let a := endpoint F G T U
  apply unit_hit (endProfile a)
  · exact (end_orthonormal a a).trans (if_pos rfl)
  · rw [show a = endpoint F G T U from rfl,packed]
    simp only [EndSpace.pack,dif_pos,read_amp last thin hx,one_mul]
    exact read_amp (g := vertical g) (vertical_rank g q).symm (vertical_thin thin) hz

theorem at_word (v : g.Ends × g.OpenOutput r q → ℂ) :
    boundaryOutput v ⟨A,X,Z⟩ = v ((T,U),word last thin hx hz) := by
  have h := congrFun (end_orthonormal.extract v) ((T,U),word last thin hx hz)
  change ∑ l, conj (endProfile ((T,U),word last thin hx hz) l) * boundaryOutput v l = _ at h
  simpa [delta last thin hx hz,Pi.single_apply] using h

theorem old_prefix {D : YoungDiagram} {T : Fill D} (Y : Tableau B) (le : D.card ≤ n)
    (nz : origin (singleRoot T) Y D.card ≠ 0) : Extends T Y := by
  rw [origin_eq _ _ le,singleRoot] at nz
  split at nz
  · rename_i he
    have t : take Y le = ⟨_,T⟩ := eq_of_heq (Sigma.mk.inj he).2
    have old := take_extends Y le
    rw [t] at old
    exact old
  · contradiction

theorem end_based (a : g.Ends × g.OpenOutput r q) (l : Label (g.rank q))
    (nz : endProfile a l ≠ 0) : Extends a.1.1 l.2.1 ∧ Extends a.1.2 l.2.2 := by
  let x := (g.lastSeam r q).symm a.2
  have t : (x.shape (r-0+q)).card = g.right.card := by
    rw [Nat.sub_zero,x.end_shape _ le_rfl]
  have L : g.right.card ≤ g.rank q :=
    (rowRank_mono g (Nat.zero_le r)).trans_eq (balance a.2).symm
  have R : g.left.card ≤ g.rank q := g.rank_mono (Nat.zero_le q)
  unfold endProfile openFinish rootedSeam rooted at nz
  dsimp only at nz
  rw [t] at nz
  exact ⟨old_prefix _ L (right_ne_zero_of_mul (left_ne_zero_of_mul nz)),
    old_prefix _ R (right_ne_zero_of_mul (right_ne_zero_of_mul nz))⟩

def pin {I J : Type} (a : I) : (J → ℂ) →ₗ[ℂ] I × J → ℂ where
  toFun f b := if b.1 = a then f b.2 else 0
  map_add' u v := by funext x;split <;> simp_all
  map_smul' c u := by funext x;split <;> simp_all

theorem pinned (T : Fill g.right) (U : Fill g.left) (v : g.OpenOutput r q → ℂ) :
    boundaryOutput (pin (T,U) v) = output last thin T U v := by
  funext l
  obtain ⟨A,X,Z⟩ := l
  by_cases h : Extends T X ∧ Extends U Z
  · rw [at_word last thin h.1 h.2,output_at last thin h.1 h.2]
    simp [pin]
  have zero : output last thin T U v ⟨A,X,Z⟩ = 0 :=
    by_contra fun e => h (based last thin T U v _ e)
  rw [zero]
  apply Finset.sum_eq_zero
  rintro ⟨⟨R,S⟩,x⟩ _
  by_cases eq : (R,S) = (T,U)
  · cases eq
    rw [show endProfile ((_,_),x) ⟨A,X,Z⟩ = 0 from by_contra fun e => h (end_based _ _ e),mul_zero]
  · simp only [pin,LinearMap.coe_mk,AddHom.coe_mk,if_neg eq,zero_mul]

end Fourier.RectangleSchedule.UnitGrid.Slice
