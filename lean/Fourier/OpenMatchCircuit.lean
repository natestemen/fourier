import Fourier.OpenMatchSlots
import Fourier.OpenPairWord
import Fourier.OpenNameCircuit

/-!
# Two simultaneous physical rank transfers for a signed rectangle

The initial registers contain physical positions of the individually
named unmatched rows and columns, plus the incidence array of the
hits. The two networks run on these position arrays without visiting
individual cells. At the output the ordered matching and the two
permutations are separate, with all scratch bits clean.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Edge Young Strip DiagramWindow CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Together
variable {g : Geometry} {r q h : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

abbrev wires (h : ℕ) := Transfer.wires h h + Transfer.wires h h + 0 + Transfer.bank h (h+1)

def word (a d : Orientation) (h : ℕ) : Circuit (wires h) :=
  onFront 0 (Transfer.bank h (h+1))
    (Together.word (Transfer.pass a h h) (Transfer.pass d h h))

theorem gates (a d : Orientation) (h : ℕ) :
    (word a d h).length ≤ 2*(90*(2^h*h^2*(17*h+1)) + 2*Transfer.width h h + 1) := by
  rw [word,onFront_size,Together.gates,two_mul]
  exact Nat.add_le_add (Transfer.pass_gates _ _ _) (Transfer.pass_gates _ _ _)

theorem space (h : ℕ) :
    wires h ≤ 2*(2^h*h^2*(17*h+1) + 2*Transfer.width h h) + (2^h+1)*(h+1) := by
  rw [two_mul]
  exact Nat.add_le_add_right (Nat.add_le_add (Transfer.pass_wires h h) (Transfer.pass_wires h h)) _

abbrev A := Live s x × (rowColors x).Names
abbrev B := Sorted s x × (rowColors x).Names × (colors x).Names

def hits (h : ℕ) (b : Live s x) : Bits (Transfer.bank h (h+1)) :=
  Transfer.bits h (h+1) (Transfer.data (h+1) (hitMap s x b))

def rowPositions (b : Live s x) (p : (rowColors x).Names) : Fin (rowCount x) → ℕ :=
  oldRow s x b ∘ ⇑((rowName x p)⁻¹ : GroupN (rowCount x))

def before (h : ℕ) (b : A s x) : Bits (wires h) :=
  layout 0 (pair (Transfer.input h h (rowPositions s x b.1 b.2) Fin.val)
    (Transfer.input h h (oldSlot s x b.1) Fin.val)) (hits s x h b.1)

def after (h : ℕ) (z : B s x) : Bits (wires h) :=
  layout 0 (pair
    (Transfer.output h h (Fin.val ∘ ⇑((rowName x z.2.1)⁻¹ : GroupN (rowCount x)))
      (oldRow s x z.1.val))
    (Transfer.output h h (Fin.val ∘ ⇑((shortName x z.2.2)⁻¹ : GroupN (left x 0)))
      (oldSlot s x z.1.val))) (hits s x h z.1.val)

variable (cols : g.rest q 0 ≤ 2^h) (rs : g.rank q - g.right.card ≤ 2^h)

include cols rs in
theorem hits_inj {a b : Live s x} (he : hits s x h a = hits s x h b) :
    hitMap s x a = hitMap s x b := by
  have bound : g.rank q - g.right.card < 2^(h+1) := by
    have : 0 < 2^h := by positivity
    rw [pow_succ]
    omega
  exact Transfer.bits_inj cols (fun i => (hitMap_le s x a i).trans_lt bound)
    (fun i => (hitMap_le s x b i).trans_lt bound) he

include cols rs in
theorem after_injective : Function.Injective (after s x h) := by
  intro a b eq
  have bank := congrArg (fun t : Bits (wires h) => t ∘ front _ 0 (Transfer.bank h (h+1))) eq
  simp only [after,front_in] at bank
  obtain ⟨rbank,cbank⟩ := pair_inj bank
  have hk := (oldSlot_fits s x a.1.val).trans cols
  have hr := (oldRow_fits s x a.1.val).trans rs
  obtain ⟨cnames,cpos⟩ := Transfer.output_inj hk
    (fun i => ((shortName x a.2.2)⁻¹ i).isLt.trans_le hk)
    (fun i => (oldSlot_lt s x a.1.val i).trans_le cols)
    (fun i => ((shortName x b.2.2)⁻¹ i).isLt.trans_le hk)
    (fun i => (oldSlot_lt s x b.1.val i).trans_le cols) cbank
  obtain ⟨rnames,rpos⟩ := Transfer.output_inj hr
    (fun i => ((rowName x a.2.1)⁻¹ i).isLt.trans_le hr)
    (fun i => (oldRow_lt s x a.1.val i).trans_le rs)
    (fun i => ((rowName x b.2.1)⁻¹ i).isLt.trans_le hr)
    (fun i => (oldRow_lt s x b.1.val i).trans_le rs) rbank
  refine Prod.ext ?_ (Prod.ext ?_ ?_)
  · apply Subtype.ext
    apply match_injective s x
    apply Prod.ext rpos
    apply Prod.ext cpos
    apply hits_inj s x cols rs
    funext i
    exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))
  · apply rowName_injective
    apply inv_injective
    exact Equiv.ext fun i => Fin.ext (congrFun rnames i)
  · apply shortName_injective
    apply inv_injective
    exact Equiv.ext fun i => Fin.ext (congrFun cnames i)

variable (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

include uniform in
def separate : A s x ≃ B s x where
  toFun u := ((removeNames s x d uniform u.1).1, u.2, (removeNames s x d uniform u.1).2)
  invFun z := ((removeNames s x d uniform).symm (z.1,z.2.2),z.2.1)
  left_inv u := by simp
  right_inv z := by simp


include cols rs uniform in
theorem on_label (u v : Orientation) (z : B s x) :
    eval (word u v h) (EuclideanSpace.basisFun _ ℂ
      (before s x h ((separate s x d uniform).symm z))) =
      ((u.character ((rowColors x).relabel z.2.1) : ℂ) *
       (v.character ((colors x).relabel z.2.2) : ℂ)) •
        EuclideanSpace.basisFun _ ℂ (after s x h z) := by
  let a := (removeNames s x d uniform).symm (z.1,z.2.2)
  have link : Linked x z.2.2 a.val z.1.val := removeNames_link s x d uniform (z.1,z.2.2)
  have e : hits s x h a = hits s x h z.1.val := by
    rw [hits,hits,Linked.hits s x (a := a) (b := z.1.val) link]
  have p : u.character ((rowName x z.2.1)⁻¹) =
      u.character ((rowColors x).relabel z.2.1) := by
    cases u <;> simp [Orientation.character,rowName_sign]
  have t : v.character ((shortName x z.2.2)⁻¹) =
      v.character ((colors x).relabel z.2.2) := by
    cases v <;> simp [Orientation.character,shortName_sign]
  have hk := (oldSlot_fits s x z.1.val).trans cols
  have hr := (oldRow_fits s x z.1.val).trans rs
  change eval _ (EuclideanSpace.basisFun _ ℂ (before s x h (a,z.2.1))) = _
  dsimp only [before,after,word,rowPositions]
  rw [Linked.oldRow s x (a := a) (b := z.1.val) link,
    Linked.old s x (a := a) (b := z.1.val) link,e,← p,← t]
  exact front_scalar (Together.evaluate
    (Transfer.evaluate u hr hr _ (oldRow_strict s x z.1.val)
      (fun i => (oldRow_lt s x z.1.val i).trans_le rs) (rowName x z.2.1)⁻¹)
    (Transfer.evaluate v hk hk _ (ordered_global s x z.1)
      (fun i => (oldSlot_lt s x z.1.val i).trans_le cols) (shortName x z.2.2)⁻¹)) 0 _

include cols rs uniform in
theorem unsigned (a : A s x) :
    eval (word .horizontal .horizontal h) (EuclideanSpace.basisFun _ ℂ (before s x h a)) =
      EuclideanSpace.basisFun _ ℂ (after s x h (separate s x d uniform a)) := by
  simpa [Orientation.character] using on_label s x cols rs d uniform .horizontal .horizontal
    (separate s x d uniform a)

include cols rs uniform in
theorem before_injective : Function.Injective (before s x h) := by
  intro a b he
  have e := (unsigned s x cols rs d uniform a).symm
  rw [he,unsigned s x cols rs d uniform] at e
  apply (separate s x d uniform).injective
  apply after_injective s x cols rs
  by_contra ne
  have t := congrArg (fun y : State (wires h) => y (after s x h (separate s x d uniform a))) e
  simp [EuclideanSpace.basisFun_apply,ne] at t

theorem weight (z : B s x) :
    raw s x ((separate s x d uniform).symm z).1.val *
      (Shuffle.oldRows x).amp ((separate s x d uniform).symm z).2 =
      normalizedMatching s x z.1.val.val * (Shuffle.oldPair x).amp z.2 := by
  change raw s x ((removeNames s x d uniform).symm (z.1,z.2.2)).val *
    (Shuffle.oldRows x).amp z.2.1 = normalizedMatching s x z.1.val.val *
      ((Shuffle.oldRows x).amp z.2.1 * (Shuffle.oldCols x).amp z.2.2)
  rw [sorted_tensor s x d uniform,Shuffle.names_family x d uniform,mul_assoc,mul_comm
    ((Shuffle.oldCols x).amp _) _]

def source (h : ℕ) : State (wires h) :=
  ∑ a : A s x, (raw s x a.1.val * (Shuffle.oldRows x).amp a.2) •
    EuclideanSpace.basisFun _ ℂ (before s x h a)

def tensor (h : ℕ) (f : (rowColors x).Names × (colors x).Names → ℂ) : State (wires h) :=
  ∑ b : Sorted s x, normalizedMatching s x b.val.val •
    ∑ p, f p • EuclideanSpace.basisFun _ ℂ (after s x h (b,p))

include cols rs uniform in
theorem extract :
    eval (word .horizontal .horizontal h) (source s x h) =
      tensor s x h (Shuffle.oldPair x).amp := by
  rw [source,← Equiv.sum_comp (separate s x d uniform).symm,Fintype.sum_prod_type]
  simp only [map_sum,map_smul,unsigned s x cols rs d uniform,Equiv.apply_symm_apply,
    weight s x d uniform,tensor,Finset.smul_sum,smul_smul]

def divisor :=
  (∏ i : Fin r, Law.root ((rowRuns x).amount i.val)) * scale x 0

private theorem char_cancel {m : ℕ} (u : Orientation) (p : GroupN m) :
    (u.character p : ℂ) * (u.character p : ℂ) = 1 := by
  have e : u.character p = u.character p⁻¹ := by cases u <;> simp [Orientation.character]
  rw [← Complex.ofReal_mul,← Complex.ofReal_one]
  exact congrArg Complex.ofReal ((congrArg (u.character _ * ·) e).trans
    (Young.Cut.character_cancel u p))

variable (a : Orientation) (same : ∀ i < r, g.sign (row i) = a)

include same uniform in
theorem character_pair (p : (rowColors x).Names × (colors x).Names) :
    (Shuffle.oldPair x).amp p =
      ((a.character ((rowColors x).relabel p.1) : ℂ) *
        (d.character ((colors x).relabel p.2) : ℂ)) / divisor x := by
  have row : (Shuffle.oldRows x).amp p.1 = (a.character ((rowColors x).relabel p.1) : ℂ) /
      (∏ i : Fin r, Law.root ((rowRuns x).amount i.val)) := by
    change (∏ i : Fin r, ((g.sign (row i.val)).character (p.1 i) : ℂ) /
      Law.root ((rowRuns x).amount i.val)) = _
    rw [(rowColors x).relabel_character,Finset.prod_div_distrib]
    refine congrArg (· / _) (Finset.prod_congr rfl fun i _ => ?_)
    rw [same i.val i.isLt]
  change (Shuffle.oldRows x).amp p.1 * (Shuffle.oldCols x).amp p.2 = _
  rw [row,← Shuffle.names_family x d uniform,namesWave,div_mul_div_comm,divisor]

include cols rs same uniform in
theorem absorb :
    eval (word a d h) (source s x h) =
      tensor s x h (fun _ => (divisor x)⁻¹) := by
  rw [source,← Equiv.sum_comp (separate s x d uniform).symm,Fintype.sum_prod_type]
  simp only [map_sum,map_smul,on_label s x cols rs d uniform a d,weight s x d uniform,
    tensor,Finset.smul_sum,smul_smul,character_pair x d uniform a same]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun p _ => ?_
  rw [mul_assoc,div_mul_eq_mul_div,mul_mul_mul_comm,char_cancel,char_cancel,one_mul,one_div]

include cols rs same uniform in
theorem restore :
    eval (reverse (word a d h)) (tensor s x h (fun _ => (divisor x)⁻¹)) = source s x h := by
  rw [eval_reverse,← absorb s x cols rs d uniform a same]
  exact (eval _).symm_apply_apply _

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
