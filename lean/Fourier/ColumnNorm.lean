import Fourier.ColumnStrip

/-!
# Distinct physical choices are orthogonal

An old image identifies its old slot. The missing slot, when it
exists, determines the new hit. Hence two different placement
histories cannot yield the same assignment, even after an arbitrary
renaming of the remaining pending columns.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.DiagramWindow
open Contents Strip Young Young.StripSeed Young.SignedInduction Young.SignedInduction.Stream
open InputStrip (Placement)

private theorem slot_eq {k h : ℕ} (p q : Placement k h)
    (e : ∀ i, p.slot i = q.slot i) : p = q := by
  cases p <;> cases q
  · rfl
  · rename_i a b
    by_cases eq : a = b
    · rw [eq]
    obtain ⟨i,hi⟩ := Fin.exists_succAbove_eq eq
    have g : a.succAbove i = b.succAbove i := e i
    exact (Fin.succAbove_ne _ _ (g.trans hi)).elim

namespace ColumnInput
variable {m M n k h r : ℕ} {s : Orientation} {K : Shape m} {R : Shape M}
  (x : ColumnInput K n)

def Separated : Prop :=
  ∀ i j : x.Index, (∀ u : Fin n, u.val < m → x.perm i u = x.perm j u) → i = j

theorem initial_separated (start : m ≤ n) (V : Tableau K) (g : GroupN n)
    (inc : OldIncreasing m g) : (initial start V g inc).Separated :=
  fun _ _ _ => Subsingleton.elim (α := Unit) _ _

theorem push_separated (sep : x.Separated) (len : M = m+k)
    (v : Valid (dualSign s) K.val R.val) (fit : M ≤ n+h) :
    (x.push len v h fit).Separated := by
  rintro ⟨i,p⟩ ⟨j,q⟩ eq
  change ∀ u : Fin (n+h), u.val < M →
    Placement.run x.start len (x.perm i) p u = Placement.run x.start len (x.perm j) q u at eq
  refine Prod.ext (sep i j ?_) (slot_eq p q ?_)
  · intro u hu
    have he := eq (u.castAdd h) (by simp only [Fin.val_castAdd]; omega)
    have hp (u' : Placement k h) (g' : GroupN n) :
        Placement.run x.start len g' u' (u.castAdd h) = (g' u).castAdd h :=
      (Placement.flow x.start len u').perm_prefix _ _ (by simpa [Placement.flow]) _ _
    rw [hp,hp] at he
    exact Fin.ext (congrArg (@Fin.val (n+h)) he)
  · intro t
    let u : Fin (n+h) := ⟨m+t.val,by omega⟩
    have he := eq u (show m+t.val < M by omega)
    rw [Placement.old_image x.start len _ p t u rfl,
      Placement.old_image x.start len _ q t u rfl] at he
    exact Fin.ext (Nat.add_left_cancel (congrArg Fin.val he))

theorem mask_injective (sep : x.Separated) (e : n = m+r) :
    Function.Injective (fun z : x.Index × GroupN r =>
      Cut.rename ((Cut.tailBand m r).embed z.2) (Cut.readMask e (x.perm z.1))) := by
  subst n
  rintro ⟨i,p⟩ ⟨j,q⟩ he
  dsimp only at he
  have hi : i = j := by
    have eq := congrArg Cut.base he
    rw [Cut.base_rename (Cut.tail_fixed p), Cut.base_rename (Cut.tail_fixed q),
      Cut.base_readMask _ _ (x.sorted i), Cut.base_readMask _ _ (x.sorted j)] at eq
    apply sep
    intro u hu
    let t : Fin m := ⟨u.val,hu⟩
    have h := DFunLike.congr_fun eq (t.castAdd r)
    rw [Equiv.Perm.mul_apply, Equiv.Perm.mul_apply, Cut.tail_fixed p t, Cut.tail_fixed q t] at h
    exact h
  subst j
  exact Prod.ext rfl (Cut.assignment_injective _ he)

private theorem sum_diagonal {ι : Type} [Fintype ι] (f : ι → ℂ)
    (sep : ∀ i j, f i ≠ 0 → f j ≠ 0 → i = j) :
    conj (∑ i, f i) * (∑ i, f i) = ∑ i, conj (f i) * f i := by
  rw [map_sum, Finset.sum_mul]
  refine Finset.sum_congr rfl fun i _ => ?_
  rw [Finset.mul_sum]
  refine Fintype.sum_eq_single i ?_
  intro j ne
  by_cases z : f i = 0
  · simp [z]
  have hj : f j = 0 := Classical.byContradiction fun nz => ne (sep j i nz z)
  rw [hj,mul_zero]

private theorem atRight_norm (Q : Tableau K) (f : Tableau K → ℂ) :
    (∑ l, conj (Cut.atRight Q f l) * Cut.atRight Q f l) = ∑ P, conj (f P) * f P := by
  rw [Fintype.sum_sigma]
  rw [Fintype.sum_eq_single K]
  · rw [Fintype.sum_prod_type]
    simp [Cut.atRight]
  · intro R ne
    simp [Cut.atRight,ne]

def mass : ℂ := ∑ i, ∑ P, conj (x.amp i P) * x.amp i P

theorem prepare_mass (sep : x.Separated) (e : n = m+r) (s : Orientation) (Q : Tableau K) :
    (∑ a, ∑ l, conj (x.prepare e s Q a l) * x.prepare e s Q a l) = x.mass := by
  let b := fun i => Cut.readMask e (x.perm i)
  let F := fun a l i => Cut.signedInput s (b i) (Cut.atRight Q (x.amp i)) a l
  have hit (a l i) (nz : F a l i ≠ 0) :
      ∃ p : GroupN r, Cut.rename ((Cut.tailBand m r).embed p) (b i) = a := by
    have hn : Cut.assignment s (b i) a ≠ 0 := by
      intro z
      simp [F,Cut.signedInput,z] at nz
    obtain ⟨p,_,hp⟩ := Finset.exists_ne_zero_of_sum_ne_zero hn
    exact ⟨p,of_not_not fun ne => hp (if_neg ne)⟩
  have distinct (a l i j) (hi : F a l i ≠ 0) (hj : F a l j ≠ 0) : i = j := by
    obtain ⟨p,hp⟩ := hit a l i hi
    obtain ⟨q,hq⟩ := hit a l j hj
    have eh : (i,p) = (j,q) := x.mask_injective sep e (hp.trans hq.symm)
    exact congrArg Prod.fst eh
  have eq (a l) : x.prepare e s Q a l = ∑ i, F a l i := by
    simp only [prepare,Finset.sum_apply,F,b]
  simp_rw [eq, fun a l => sum_diagonal _ (distinct a l)]
  simp_rw [show ∀ a, (∑ l, ∑ i, conj (F a l i) * F a l i) =
    ∑ i, ∑ l, conj (F a l i) * F a l i from fun _ => Finset.sum_comm]
  rw [Finset.sum_comm]
  refine Finset.sum_congr rfl fun i _ => ?_
  let y := Cut.atRight Q (x.amp i)
  have factor (a l) : conj (F a l i) * F a l i =
      ((Cut.assignment s (b i) a ^ 2 : ℝ) : ℂ) * (conj (y l) * y l) := by
    simp only [F,Cut.signedInput,y,map_mul,Complex.conj_ofReal,Complex.ofReal_pow]
    ring
  simp_rw [factor, ← Finset.mul_sum]
  rw [← Finset.sum_mul, ← Complex.ofReal_sum, Cut.assignment_norm, Complex.ofReal_one, one_mul]
  exact atRight_norm Q _

theorem push_mass (len : M = m+k) (v : Valid (dualSign s) K.val R.val)
    (fit : M ≤ n+h) (hit : h = k ∨ h = k+1) :
    (x.push len v h fit).mass = x.mass := by
  let f (i : x.Index) (p : Placement k h) (W : Tableau R) (V : Tableau K) :=
    ((p.weight (dualSign s) * vector v len V W : ℝ) : ℂ) * x.amp i V
  have distinct (i p W V U) (hv : f i p W V ≠ 0) (hu : f i p W U ≠ 0) : V = U := by
    have nz (T : Tableau K) (ht : f i p W T ≠ 0) : vector v len T W ≠ 0 := by
      intro z
      simp [f,z] at ht
    have h₁ := vector_prefix v len V W (nz _ hv)
    have h₂ := vector_prefix v len U W (nz _ hu)
    apply Tableau.ext
    intro j
    exact (h₁ ⟨j.val,by omega⟩ j rfl).symm.trans (h₂ _ j rfl)
  have square (i p W V) : conj (f i p W V) * f i p W V =
      ((p.weight (dualSign s) ^ 2 : ℝ) : ℂ) * (((vector v len V W ^ 2 : ℝ) : ℂ) *
      (conj (x.amp i V) * x.amp i V)) := by
    simp only [f, Complex.ofReal_mul, map_mul, Complex.conj_ofReal, Complex.ofReal_pow]
    ring
  change (∑ z : x.Index × Placement k h, ∑ W,
    conj (∑ V, f z.1 z.2 W V) * (∑ V, f z.1 z.2 W V)) = _
  rw [Fintype.sum_prod_type]
  refine Finset.sum_congr rfl fun i _ => ?_
  have fix (p : Placement k h) :
      (∑ W, conj (∑ V, f i p W V) * (∑ V, f i p W V)) =
      ((p.weight (dualSign s) ^ 2 : ℝ) : ℂ) * ∑ V, conj (x.amp i V) * x.amp i V := by
    simp_rw [fun W => sum_diagonal _ (distinct i p W), square, ← Finset.mul_sum]
    rw [Finset.sum_comm]
    congr 1
    refine Finset.sum_congr rfl fun V _ => ?_
    rw [← Finset.sum_mul, ← Complex.ofReal_sum, vector_norm, Complex.ofReal_one, one_mul]
  simp_rw [fix]
  rw [← Finset.sum_mul, ← Complex.ofReal_sum, Placement.weight_norm _ hit,
    Complex.ofReal_one, one_mul]

theorem initial_mass (start : m ≤ n) (V : Tableau K) (g : GroupN n)
    (inc : OldIncreasing m g) : (initial start V g inc).mass = 1 := by
  simp [mass,initial]

end ColumnInput

namespace RowPath
variable {z a M N : ℕ} {A : Shape z} {R : Shape M} {s : Orientation}
  (rows : RowPath s A a R N) (x : ColumnInput A a)

theorem separated (sep : x.Separated) : (rows.input x).Separated := by
  induction rows with
  | nil => exact sep
  | snoc rows len old hit ih => exact ColumnInput.push_separated _ ih _ _ _

theorem mass : (rows.input x).mass = x.mass := by
  induction rows with
  | nil => rfl
  | snoc rows len old hit ih =>
    rw [input,ColumnInput.push_mass _ _ _ _ hit,ih]

theorem normalized (start : z ≤ a) (V : Tableau A) (g : GroupN a) (inc : OldIncreasing z g)
    {r : ℕ} (e : N = M+r) (Q : Tableau R) :
    let f := (rows.input (ColumnInput.initial start V g inc)).prepare e s Q
    (∑ b, ∑ l, conj (f b l) * f b l) = 1 := by
  dsimp only
  rw [ColumnInput.prepare_mass _ (rows.separated _ (ColumnInput.initial_separated _ _ _ _)),
    mass, ColumnInput.initial_mass]

end RowPath
end Fourier.DiagramWindow
