import Fourier.OpenLanePacket
import Fourier.CircuitCode

/-!
# Clean signed relabeling of the two independent permutation registers

The input is the packet of actual inverse permutation entries. The
output is the matching register and the old permutation registers.
One public word works for every shape and every matching whose active
sizes fit in the two banks. All hits stay in place. Both the signed
and the unsigned word have the same gate and workspace bounds.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
open Young UnitGrid Young.Cut.Panel Contents Edge EndSpace Strip DiagramWindow
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Together
variable {g : Geometry} {r q i j m k h : ℕ} (s : g.Opposite r q) (x : g.OpenInput r q)

def stored (h : ℕ) (b : Live s x) : Bits (witnessBits h) :=
  pair (Transfer.bits h h (Transfer.data h (fun t => (ends s x b (cell x t)).2 - g.right.card)))
    (Transfer.bits h h (Transfer.data h (fun t => (ends s x b (cell x t)).1 - g.left.card)))

theorem incident_eq {u : A s x} {p : Full g r q} (e : Explains s x u p) (h : ℕ) :
    incident x h p = stored s x h u.1 := by
  have t (c : Hit x) := (e.pin s x c).unique s x (end_pin s x u.1 c)
  have er : packetRow x p = fun i => (ends s x u.1 (cell x i)).2 - g.right.card :=
    funext fun i => congrArg (· - g.right.card) (t (cell x i)).2
  have ec : packetCol x p = fun i => (ends s x u.1 (cell x i)).1 - g.left.card :=
    funext fun i => congrArg (· - g.left.card) (t (cell x i)).1
  rw [incident,er,ec];rfl

def result (h : ℕ) (z : B s x) : Bits (tape h) :=
  layout 0 (pair
    (Transfer.output h h (Fin.val ∘ ⇑((rowName x z.2.1)⁻¹ : GroupN (rowCount x)))
      (oldRow s x z.1.val))
    (Transfer.output h h (Fin.val ∘ ⇑((shortName x z.2.2)⁻¹ : GroupN (left x 0)))
      (oldSlot s x z.1.val))) (stored s x h z.1.val)

def circuit (a d : Orientation) (h : ℕ) : Circuit (tape h) :=
  onFront 0 (witnessBits h) (Together.word (Transfer.pass a h h) (Transfer.pass d h h))

theorem circuit_gates (a d : Orientation) (h : ℕ) :
    (circuit a d h).length ≤ 2*(90*(2^h*h^2*(17*h+1)) + 2*Transfer.width h h + 1) := by
  rw [circuit,onFront_size,Together.gates,two_mul]
  exact Nat.add_le_add (Transfer.pass_gates _ _ _) (Transfer.pass_gates _ _ _)

theorem circuit_wires (h : ℕ) :
    tape h ≤ 2*(2^h*h^2*(17*h+1) + 2*Transfer.width h h) + 2*((2^h+1)*h) := by
  rw [two_mul,two_mul ((2^h+1)*h)]
  exact Nat.add_le_add_right (Nat.add_le_add (Transfer.pass_wires h h) (Transfer.pass_wires h h)) _

variable (cols : g.rest q 0 ≤ 2^h) (rs : g.rank q - g.right.card ≤ 2^h)
  (d : Orientation) (uniform : ∀ i < q, g.sign (col i) = d)

def relabel : Full g r q ≃ B s x :=
  (allLanes s x).symm.trans (separate s x d uniform)

include cols rs in
theorem packet_action (a v : Orientation) (z : B s x) :
    eval (circuit a v h) (EuclideanSpace.basisFun _ ℂ
      (packet x h ((relabel s x d uniform).symm z))) =
      ((a.character ((rowColors x).relabel z.2.1) : ℂ) *
       (v.character ((colors x).relabel z.2.2) : ℂ)) •
        EuclideanSpace.basisFun _ ℂ (result s x h z) := by
  let u := (separate s x d uniform).symm z
  have e := (realizes s x u).1
  have link : Linked x z.2.2 u.1.val z.1.val := removeNames_link s x d uniform (z.1,z.2.2)
  have eh : stored s x h u.1 = stored s x h z.1.val := by
    rw [stored,stored,ends_eq s x (a := u.1) (b := z.1.val) link]
  have p : a.character ((rowName x z.2.1)⁻¹) =
      a.character ((rowColors x).relabel z.2.1) := by
    cases a <;> simp [Orientation.character,rowName_sign]
  have t : v.character ((shortName x z.2.2)⁻¹) =
      v.character ((colors x).relabel z.2.2) := by
    cases v <;> simp [Orientation.character,shortName_sign]
  have hk := (oldSlot_fits s x z.1.val).trans cols
  have hr := (oldRow_fits s x z.1.val).trans rs
  change eval _ (EuclideanSpace.basisFun _ ℂ (packet x h (allLanes s x u))) = _
  rw [packet,incident_eq s x e,eh,← e.row s x,← e.col s x,rowPositions,
    Linked.oldRow s x (a := u.1) (b := z.1.val) link,
    Linked.old s x (a := u.1) (b := z.1.val) link,← p,← t]
  exact front_scalar (Together.evaluate
    (Transfer.evaluate a hr hr _ (oldRow_strict s x z.1.val)
      (fun i => (oldRow_lt s x z.1.val i).trans_le rs) (rowName x z.2.1)⁻¹)
    (Transfer.evaluate v hk hk _ (ordered_global s x z.1)
      (fun i => (oldSlot_lt s x z.1.val i).trans_le cols) (shortName x z.2.2)⁻¹)) 0 _

include cols rs in
theorem unsigned_action (p : Full g r q) :
    eval (circuit .horizontal .horizontal h) (EuclideanSpace.basisFun _ ℂ (packet x h p)) =
      EuclideanSpace.basisFun _ ℂ (result s x h (relabel s x d uniform p)) := by
  simpa [Orientation.character] using packet_action s x cols rs d uniform .horizontal .horizontal
    (relabel s x d uniform p)

include cols rs uniform in
theorem result_injective : Function.Injective (result s x h) := by
  intro a b he
  apply (relabel s x d uniform).symm.injective
  apply packet_injective s x cols rs
  have e : EuclideanSpace.basisFun _ ℂ (packet x h ((relabel s x d uniform).symm a)) =
      EuclideanSpace.basisFun _ ℂ (packet x h ((relabel s x d uniform).symm b)) := by
    apply (eval (circuit .horizontal .horizontal h)).injective
    rw [unsigned_action s x cols rs d uniform,unsigned_action s x cols rs d uniform,
      Equiv.apply_symm_apply,Equiv.apply_symm_apply,he]
  by_contra diff
  have t := congrArg (fun y : State (tape h) => y (packet x h ((relabel s x d uniform).symm a))) e
  simp [EuclideanSpace.basisFun_apply,diff] at t


include s cols rs in
def inputCode : Full g r q ↪ Bits (tape h) := ⟨packet x h,packet_injective s x cols rs⟩

include cols rs uniform in
def outputCode : B s x ↪ Bits (tape h) := ⟨result s x h,result_injective s x cols rs d uniform⟩

def transfer (a v : Orientation) (w : EuclideanSpace ℂ (Full g r q)) : EuclideanSpace ℂ (B s x) :=
  WithLp.toLp 2 fun z => w ((relabel s x d uniform).symm z) *
    ((a.character ((rowColors x).relabel z.2.1) : ℂ) * (v.character ((colors x).relabel z.2.2) : ℂ))

theorem coherent (a v : Orientation) (w : EuclideanSpace ℂ (Full g r q)) :
    eval (circuit a v h) (Code.encode (inputCode s x cols rs) w) =
      Code.encode (outputCode s x cols rs d uniform) (transfer s x d uniform a v w) := by
  conv_lhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr w]
  conv_rhs => rw [← (EuclideanSpace.basisFun _ ℂ).sum_repr (transfer s x d uniform a v w)]
  simp only [map_sum,map_smul,EuclideanSpace.basisFun_repr,Code.basis]
  rw [← Equiv.sum_comp (relabel s x d uniform).symm]
  refine Finset.sum_congr rfl fun z _ => ?_
  simp only [inputCode,Function.Embedding.coeFn_mk,packet_action s x cols rs d uniform,
    smul_smul]
  rfl

theorem value_relabel (z : B s x) :
    value ((relabel s x d uniform).symm z) =
      normalizedMatching s x z.1.val.val * (Shuffle.oldPair x).amp z.2 :=
  (realizes s x ((separate s x d uniform).symm z)).2.trans (weight s x d uniform z)

def independent (g : Geometry) (r q : ℕ) : EuclideanSpace ℂ (Full g r q) :=
  WithLp.toLp 2 value

def factored (f : (rowColors x).Names × (colors x).Names → ℂ) : EuclideanSpace ℂ (B s x) :=
  WithLp.toLp 2 fun z => normalizedMatching s x z.1.val.val * f z.2

theorem split :
    eval (circuit .horizontal .horizontal h)
        (Code.encode (inputCode s x cols rs) (independent g r q)) =
      Code.encode (outputCode s x cols rs d uniform) (factored s x (Shuffle.oldPair x).amp) := by
  rw [coherent s x cols rs d uniform]
  apply congrArg
  ext z
  change value _ * _ = _
  rw [value_relabel s x d uniform]
  simp [Orientation.character,factored]

variable (a : Orientation) (same : ∀ i < r, g.sign (row i) = a)

private theorem char_sq {n : ℕ} (a : Orientation) (p : GroupN n) :
    (a.character p : ℂ) * (a.character p : ℂ) = 1 := by
  have e : a.character p = a.character p⁻¹ := by cases a <;> simp [Orientation.character]
  rw [← Complex.ofReal_mul,← Complex.ofReal_one]
  exact congrArg Complex.ofReal ((congrArg (a.character _ * ·) e).trans
    (Young.Cut.character_cancel a p))

include same in
theorem split_uniform :
    eval (circuit a d h) (Code.encode (inputCode s x cols rs) (independent g r q)) =
      Code.encode (outputCode s x cols rs d uniform)
        (factored s x (fun _ => (divisor x)⁻¹)) := by
  rw [coherent s x cols rs d uniform]
  apply congrArg
  ext z
  change value ((relabel s x d uniform).symm z) *
    ((a.character ((rowColors x).relabel z.2.1) : ℂ) *
     (d.character ((colors x).relabel z.2.2) : ℂ)) = normalizedMatching s x z.1.val.val * _
  rw [value_relabel,character_pair x d uniform a same,
    mul_assoc,div_mul_eq_mul_div,mul_mul_mul_comm,char_sq,char_sq,one_mul,one_div]

include same in
theorem reverse_split :
    eval (reverse (circuit a d h)) (Code.encode (outputCode s x cols rs d uniform)
        (factored s x (fun _ => (divisor x)⁻¹))) =
      Code.encode (inputCode s x cols rs) (independent g r q) := by
  rw [eval_reverse,← split_uniform s x cols rs d uniform a same]
  exact (eval _).symm_apply_apply _

end Fourier.RectangleSchedule.Geometry.Inbound.MatchCircuit
