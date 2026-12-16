import Fourier.PanelMargins

/-!
# The exchanged image lies in the destination span

Only public lengths and the matching prefix diagram are needed. In
particular, the destination need not come with a choice of valid chain.
All amplitudes outside the destination character sector vanish.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.Cut.Panel
open Contents Equiv Strip StripSeed SignedInduction RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

variable {n m d r : ℕ} {B : Shape n} {A : Shape m}

theorem acts_mul (p q : GroupN n) (z : Tableau B → ℂ) :
    acts B (p * q) z = acts B p (acts B q z) := by
  funext U
  simp only [acts,(representation _).mul,Matrix.mul_apply,Complex.ofReal_sum,Complex.ofReal_mul,
    Finset.mul_sum,Finset.sum_mul,mul_assoc]
  rw [Finset.sum_comm]

theorem acts_swap (p : GroupN n) (z : Tableau B → ℂ)
    (i j : Fin n) (eq : acts B (swap i j) z = z) :
    acts B (swap (p i) (p j)) (acts B p z) = acts B p z := by
  have e : swap (p i) (p j) * p = p * swap i j := by
    apply Equiv.ext
    intro t
    simp only [Perm.mul_apply,swap_apply_def,p.injective.eq_iff]
    split_ifs <;> rfl
  rw [← acts_mul,e,acts_mul,eq]

theorem interval_preserves (I : Interval n d) (p : GroupN d) (Y U : Tableau B)
    (nz : (representation n).rep B (I.embed p) Y U ≠ 0)
    (a : Fin n) (ha : ∀ i, a ≠ I.slot i) : Y.box a = U.box a := by
  induction p using PermLift.induction generalizing Y U with
  | one =>
    rw [map_one,(representation _).one,Matrix.one_apply] at nz
    split at nz
    · subst U;rfl
    · contradiction
  | step p i j adj ih =>
    rw [map_mul,Interval.embed_swap,(representation _).mul,Matrix.mul_apply] at nz
    obtain ⟨V,_,hv⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
    rw [ih Y V (left_ne_zero_of_mul hv)]
    by_cases same : V = U
    · rw [same]
    have he := right_ne_zero_of_mul hv
    rw [representation_swap B _ _ (I.adj i j adj)] at he
    rw [generator_support (I.adj i j adj) V U same he a,
      swap_apply_of_ne_of_ne (ha i) (ha j)]

namespace Series
variable (X : Series n r) (Z : Plan r) (g : Geometry) (base : X.D 0 = g.right)
  (lengths : ∀ i : Fin r, g.capacity (row (Z.perm i).val) = X.amount i.val)
  (pos : ∀ i < r, X.sign i = .horizontal)

include base in
theorem moved_based (T : Fill g.right) :
    Based T (acts B (X.physical Z).perm (X.wave (singleRoot T))) := by
  intro U nz
  obtain ⟨Y,_,hy⟩ := Finset.exists_ne_zero_of_sum_ne_zero nz
  have low : g.right.card = X.cut 0 := (congrArg YoungDiagram.card base).symm
  have fit := (X.mono (Nat.zero_le Z.a) (Z.ab.trans (Z.bc.trans Z.fit)))
  have le : g.right.card ≤ n := low.le.trans ((X.mono (Nat.zero_le _) le_rfl).trans_eq X.final)
  have hz := right_ne_zero_of_mul (right_ne_zero_of_mul hy)
  rw [base,origin_eq _ _ le,singleRoot] at hz
  split at hz
  · rename_i eq
    have he : take Y le = ⟨_,T⟩ := eq_of_heq (Sigma.mk.inj eq).2
    have pre := take_extends Y le
    rw [he] at pre
    intro a b val
    refine (interval_preserves (X.physical Z).interval _ U Y
      (Complex.ofReal_ne_zero.mp (left_ne_zero_of_mul hy)) a ?_).trans (pre a b val)
    intro i same
    have : a.val = X.cut Z.a + i.val := congrArg Fin.val same
    omega
  · contradiction

include pos in
theorem positive_run (z : Root) (i : Fin r) (a b : Fin n)
    (ha : a ∈ run X.labels (i.natAdd (X.cut 0)))
    (hb : b ∈ run X.labels (i.natAdd (X.cut 0))) :
    acts B (swap a b) (X.wave z) = X.wave z := by
  rw [X.in_run] at ha hb
  obtain ⟨j,rfl⟩ := X.contains i a ha.1 ha.2
  obtain ⟨k,rfl⟩ := X.contains i b hb.1 hb.2
  rw [← Interval.embed_swap,X.wave_action,pos _ i.isLt,Orientation.character,
    Complex.ofReal_one,one_smul]

include base lengths pos in
theorem moved_inv (z : Root) (j : ℕ) (hj : j < r) :
    Invariant (rowRank g j) (rowRank g (j+1)) (acts B (X.physical Z).perm (X.wave z)) := by
  intro a b lo hi adj
  let t : Fin r := ⟨j,hj⟩
  obtain ⟨i,eq⟩ := Z.perm.surjective t
  have slots : run (X.transported Z) ((X.order Z).names (i.natAdd (X.cut 0))) =
      (run X.labels (i.natAdd (X.cut 0))).image (X.physical Z).perm :=
    (X.order Z).slots _
  rw [X.names_run,eq] at slots
  have member (u : Fin n) (h : rowRank g j ≤ u.val ∧ u.val < rowRank g (j+1)) :
      u ∈ (run X.labels (i.natAdd (X.cut 0))).image (X.physical Z).perm :=
    slots ▸ (X.routed_mem Z g base lengths t u).mpr h
  obtain ⟨u,hu,rfl⟩ := Finset.mem_image.mp (member a ⟨lo,by omega⟩)
  obtain ⟨v,hv,rfl⟩ := Finset.mem_image.mp (member b ⟨by omega,hi⟩)
  exact acts_swap _ _ _ _ (X.positive_run pos z i u v hu hv)

include base lengths pos in
theorem moved_span (pos' : ∀ i < r, g.sign (row i) = .horizontal) (T : Fill g.right) :
    acts B (X.physical Z).perm (X.wave (singleRoot T)) ∈ Submodule.span ℂ (chains g r B T) :=
  span_chains T (X.routed_last Z g base lengths) pos' _
    (X.moved_based Z g base T) (X.moved_inv Z g base lengths pos _)

end Series
end Fourier.Young.Cut.Panel
