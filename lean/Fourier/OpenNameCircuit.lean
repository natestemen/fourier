import Fourier.OpenNameSlots
import Fourier.OpenRankWord

/-!
# Physical extraction of the old column names of an assignment

A single word handles all run boundaries and all live matching masks
inside the public bounds. The row array is an untouched spectator.
The unsigned word retains the character state. The signed word
absorbs it, leaving an independent uniform permutation state.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.NameCircuit
open Edge Young Strip CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic
variable {g : Geometry} {r q h : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

abbrev wires (h : ℕ) := Transfer.wires h h + 0 + Transfer.bank h (h+1)

def word (d : Orientation) (h : ℕ) : Circuit (wires h) :=
  onFront 0 (Transfer.bank h (h+1)) (Transfer.pass d h h)

theorem gates (d : Orientation) (h : ℕ) :
    (word d h).length ≤ 90*(2^h*h^2*(17*h+1)) + 2*Transfer.width h h + 1 := by
  rw [word,onFront_size]
  exact Transfer.pass_gates _ _ _

theorem space (h : ℕ) :
    wires h ≤ 2^h*h^2*(17*h+1) + 2*Transfer.width h h + (2^h+1)*(h+1) :=
  Nat.add_le_add_right (Transfer.pass_wires h h) _

def rows (h : ℕ) (b : Live s x) : Bits (Transfer.bank h (h+1)) :=
  Transfer.bits h (h+1) (Transfer.data (h+1) (rowSlot s x b))

def before (h : ℕ) (b : Live s x) : Bits (wires h) :=
  layout 0 (Transfer.input h h (oldSlot s x b) Fin.val) (rows s x h b)

def after (h : ℕ) (z : Sorted s x × (colors x).Names) : Bits (wires h) :=
  layout 0 (Transfer.output h h (Fin.val ∘ ⇑((shortName x z.2)⁻¹ : GroupN (left x 0)))
    (oldSlot s x z.1.val)) (rows s x h z.1.val)

variable (cols : g.rest q 0 ≤ 2^h) (rs : g.rank q - g.right.card ≤ 2^h)

include cols rs in
theorem rows_inj {a b : Live s x} (he : rows s x h a = rows s x h b) :
    rowSlot s x a = rowSlot s x b := by
  have bound : g.rank q - (chain x 0).card ≤ 2^(h+1) := by
    have hc := (oldSlot_fits s x a).trans cols
    unfold left at hc
    rw [pow_succ]
    omega
  exact Transfer.bits_inj rs (fun i => (rowSlot_lt s x a i).trans_le bound)
    (fun i => (rowSlot_lt s x b i).trans_le bound) he

include cols rs in
theorem before_injective : Function.Injective (before s x h) := by
  intro a b eq
  have bank := congrArg (fun t : Bits (wires h) => t ∘ front _ 0 (Transfer.bank h (h+1))) eq
  simp only [before,front_in] at bank
  have hk := (oldSlot_fits s x a).trans cols
  have e := (Transfer.input_inj hk (fun i => (oldSlot_lt s x a i).trans_le cols)
    (fun i => i.isLt.trans_le hk) (fun i => (oldSlot_lt s x b i).trans_le cols)
    (fun i => i.isLt.trans_le hk) bank).1
  apply slots_injective s x
  apply Prod.ext e
  apply rows_inj s x cols rs
  funext i
  exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))

include cols rs in
theorem after_injective : Function.Injective (after s x h) := by
  intro a b eq
  have bank := congrArg (fun t : Bits (wires h) => t ∘ front _ 0 (Transfer.bank h (h+1))) eq
  simp only [after,front_in] at bank
  have hk := (oldSlot_fits s x a.1.val).trans cols
  obtain ⟨names,old⟩ := Transfer.output_inj hk
    (fun i => ((shortName x a.2)⁻¹ i).isLt.trans_le hk)
    (fun i => (oldSlot_lt s x a.1.val i).trans_le cols)
    (fun i => ((shortName x b.2)⁻¹ i).isLt.trans_le hk)
    (fun i => (oldSlot_lt s x b.1.val i).trans_le cols) bank
  apply Prod.ext
  · apply Subtype.ext
    apply slots_injective s x
    apply Prod.ext old
    apply rows_inj s x cols rs
    funext i
    exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))
  · apply shortName_injective
    apply inv_injective
    exact Equiv.ext fun i => Fin.ext (congrFun names i)


variable (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

include cols uniform in
theorem on_label (phase : Orientation) (z : Sorted s x × (colors x).Names) :
    eval (word phase h) (EuclideanSpace.basisFun _ ℂ
      (before s x h ((removeNames s x d uniform).symm z))) =
      (phase.character ((colors x).relabel z.2) : ℂ) •
        EuclideanSpace.basisFun _ ℂ (after s x h z) := by
  let a := (removeNames s x d uniform).symm z
  have link : Linked x z.2 a.val z.1.val := removeNames_link s x d uniform z
  have r : rows s x h a = rows s x h z.1.val := by
    rw [rows,rows,Linked.row s x (a := a) (b := z.1.val) link]
  have p : phase.character ((shortName x z.2)⁻¹) =
      phase.character ((colors x).relabel z.2) := by
    cases phase <;> simp [Orientation.character,shortName_sign]
  have hk := (oldSlot_fits s x z.1.val).trans cols
  unfold before after word
  rw [Linked.old s x (a := a) (b := z.1.val) link,r,← p]
  exact front_scalar (Transfer.evaluate phase hk hk _ (ordered_global s x z.1)
    (fun i => (oldSlot_lt s x z.1.val i).trans_le cols) (shortName x z.2)⁻¹) 0 _

include cols uniform in
theorem unsigned (a : Live s x) :
    eval (word .horizontal h) (EuclideanSpace.basisFun _ ℂ (before s x h a)) =
      EuclideanSpace.basisFun _ ℂ (after s x h (removeNames s x d uniform a)) := by
  simpa [Orientation.character] using on_label s x cols d uniform .horizontal
    (removeNames s x d uniform a)

def source (h : ℕ) : State (wires h) :=
  ∑ a : Live s x, raw s x a.val • EuclideanSpace.basisFun _ ℂ (before s x h a)

def tensor (h : ℕ) (f : (colors x).Names → ℂ) : State (wires h) :=
  ∑ b : Sorted s x, normalizedMatching s x b.val.val •
    ∑ τ, f τ • EuclideanSpace.basisFun _ ℂ (after s x h (b,τ))

include cols uniform in
theorem extract :
    eval (word .horizontal h) (source s x h) = tensor s x h (namesWave x d) := by
  rw [source,← Equiv.sum_comp (removeNames s x d uniform).symm,Fintype.sum_prod_type]
  simp only [map_sum,map_smul,unsigned s x cols d uniform,Equiv.apply_symm_apply,
    sorted_tensor s x d uniform,tensor,Finset.smul_sum,smul_smul]

include cols uniform in
theorem absorb :
    eval (word d h) (source s x h) = tensor s x h (fun _ => (scale x 0)⁻¹) := by
  rw [source,← Equiv.sum_comp (removeNames s x d uniform).symm,Fintype.sum_prod_type]
  simp only [map_sum,map_smul,on_label s x cols d uniform,sorted_tensor s x d uniform,
    tensor,Finset.smul_sum,smul_smul,namesWave]
  refine Finset.sum_congr rfl fun b _ => Finset.sum_congr rfl fun τ _ => ?_
  have e : d.character ((colors x).relabel τ) =
      d.character ((colors x).relabel τ)⁻¹ := by cases d <;> simp [Orientation.character]
  have c : (d.character ((colors x).relabel τ) : ℂ) *
      (d.character ((colors x).relabel τ) : ℂ) = 1 := by
    rw [← Complex.ofReal_mul,← Complex.ofReal_one]
    exact congrArg Complex.ofReal ((congrArg (d.character _ * ·) e).trans
      (Young.Cut.character_cancel d _))
  rw [mul_assoc,div_mul_eq_mul_div,c,one_div]

include cols uniform in
theorem restore :
    eval (reverse (word d h)) (tensor s x h (fun _ => (scale x 0)⁻¹)) = source s x h := by
  rw [eval_reverse,← absorb s x cols d uniform]
  exact (eval _).symm_apply_apply _

end Fourier.RectangleSchedule.Geometry.Inbound.NameCircuit
