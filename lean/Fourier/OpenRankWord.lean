import Fourier.BooleanOpen
import Fourier.RankCircuit
import Fourier.PermutationLabels
import Fourier.StripCharacter

/-!
# A padded reversible rank transfer

Both choices of phase use a single word for every active length.
The first input bank holds distinct positions and the second holds
ordered ordinals. The output records the ranking permutation and the
sorted positions, with all work wires reset.
-/

noncomputable section
namespace Fourier.CliffordT.Boolean.Arithmetic.Transfer
open Frame Exterior.Rank Comparator Involution Strip
variable {h w k : ℕ}

def pass (d : Orientation) (h w : ℕ) : Circuit (wires h w) :=
  let T := compiled h w
  Involution.word T.left.tape (extract h w T) (match d with
    | .vertical => T.sign
    | .horizontal => lift (count_ge w (sort h id) 0) (last h w))

theorem pass_gates (d : Orientation) (h w : ℕ) :
    (pass d h w).length ≤ 90*(2^h*h^2*(17*w+1)) + 2*width h w + 1 :=
  (price _ _ _).trans (by gcongr; exact workspace h w)

theorem pass_wires (h w : ℕ) :
    wires h w ≤ 2^h*h^2*(17*w+1) + 2*width h w := by
  unfold wires
  have := workspace h w
  omega

theorem on_sorted (d : Orientation) (v u : Sorted w k) (σ : Equiv.Perm (Fin k))
    (hk : k ≤ 2^h) :
    eval (pass d h w) (before v u σ h) = (d.character σ : ℂ) • after v u σ h := by
  cases d with
  | vertical =>
    simpa [Orientation.character,Exterior.phase,pass,circuit] using signed_transfer v u σ hk
  | horizontal =>
    let T := compiled h w
    let sign := lift (count_ge w (sort h id) 0) (last h w)
    have he : T.left.tape.values (pack h w (v.rows σ) (u.rows 1)) sign = false :=
      ((keeps (sort h id) (left h w) (right h w) (last h w)).use _ _ _).trans (last_at h w _ _)
    have e := Involution.transfer T.left.tape (extract h w T) sign _ _
      (computed v u σ hk).1 (computed u v σ hk).1
    rw [he] at e
    simpa only [Orientation.character,Complex.ofReal_one,factor] using e

def data (w : ℕ) (f : Fin k → ℕ) (i : ℕ) :=
  Digit.binary w (if hi : i < k then f ⟨i,hi⟩ else 2^w-1)

def numeric (f : Fin k → ℕ) (inc : StrictMono f) (fit : ∀ i, f i < 2^w) :
    Sorted w k where
  live i := Digit.binary w (f i)
  pad := Digit.binary w (2^w-1)
  ordered := by
    intro i j hij
    simp only [Function.comp_apply,Frame.key,Function.comp_id,
      Digit.binary_value _ _ (fit _),Int.ofNat_lt]
    exact inc hij
  above := by
    intro i
    have t : 2^w-1 < 2^w := Nat.sub_lt (by positivity) (by decide)
    simp only [Frame.key,Function.comp_id,Digit.binary_value _ _ (fit _),
      Digit.binary_value _ _ t,Int.ofNat_le]
    exact Nat.le_sub_one_of_lt (fit _)

theorem numeric_rows (f : Fin k → ℕ) (inc : StrictMono f) (fit : ∀ i, f i < 2^w)
    (σ : Equiv.Perm (Fin k)) :
    (numeric f inc fit).rows σ = data w (f ∘ σ) := by
  funext i
  unfold Exterior.Rank.Array.rows data
  split <;> rfl

def input (h w : ℕ) (u v : Fin k → ℕ) : Bits (wires h w) :=
  layout (scratch h w) (pack h w (data w u) (data w v)) (Involution.zero _)

def output (h w : ℕ) (u v : Fin k → ℕ) : Bits (wires h w) :=
  layout (scratch h w) (Involution.zero _) (pack h w (data w u) (data w v))

theorem evaluate (d : Orientation) (hk : k ≤ 2^h) (hw : k ≤ 2^w)
    (f : Fin k → ℕ) (inc : StrictMono f) (fit : ∀ i, f i < 2^w)
    (σ : Equiv.Perm (Fin k)) :
    eval (pass d h w) (EuclideanSpace.basisFun _ ℂ (input h w (f ∘ σ) Fin.val)) =
      (d.character σ : ℂ) • EuclideanSpace.basisFun _ ℂ (output h w (Fin.val ∘ σ) f) := by
  have e := on_sorted d (numeric f inc fit) (numeric (@Fin.val k) (fun _ _ e => e)
      (fun i => i.isLt.trans_le hw)) σ hk
  simp only [before,after,numeric_rows] at e
  exact e


theorem bits_inj (hk : k ≤ 2^h) {u v : Fin k → ℕ}
    (hu : ∀ i, u i < 2^w) (hv : ∀ i, v i < 2^w)
    (eq : bits h w (data w u) = bits h w (data w v)) : u = v := by
  funext i
  have e : Digit.binary w (u i) = Digit.binary w (v i) := by
    funext j
    have a := congrFun eq (finProdFinEquiv ((⟨i.val,by omega⟩ : Fin (2^h+1)),j))
    simpa only [bits,Equiv.symm_apply_apply,data,dif_pos i.isLt] using a
  exact (Digit.binary_value _ _ (hu i)).symm.trans
    ((congrArg Compare.value e).trans (Digit.binary_value _ _ (hv i)))

theorem pack_inj (hk : k ≤ 2^h) {x y u v : Fin k → ℕ}
    (hx : ∀ i, x i < 2^w) (hy : ∀ i, y i < 2^w)
    (hu : ∀ i, u i < 2^w) (hv : ∀ i, v i < 2^w)
    (eq : pack h w (data w x) (data w y) = pack h w (data w u) (data w v)) :
    x = u ∧ y = v := by
  have both : Fin.append (bits h w (data w x)) (bits h w (data w y)) =
      Fin.append (bits h w (data w u)) (bits h w (data w v)) := by
    funext i
    simpa only [pack,Fin.snoc_castSucc] using congrFun eq i.castSucc
  constructor
  · apply bits_inj hk hx hu
    funext i
    simpa only [Fin.append_left] using congrFun both (i.castAdd (bank h w))
  · apply bits_inj hk hy hv
    funext i
    simpa only [Fin.append_right] using congrFun both (i.natAdd (bank h w))

theorem input_inj (hk : k ≤ 2^h) {x y u v : Fin k → ℕ}
    (hx : ∀ i, x i < 2^w) (hy : ∀ i, y i < 2^w)
    (hu : ∀ i, u i < 2^w) (hv : ∀ i, v i < 2^w)
    (eq : input h w x y = input h w u v) : x = u ∧ y = v := by
  apply pack_inj hk hx hy hu hv
  funext i
  exact (layout_input _ _ i).symm.trans ((congrFun eq _).trans (layout_input _ _ i))

theorem output_inj (hk : k ≤ 2^h) {x y u v : Fin k → ℕ}
    (hx : ∀ i, x i < 2^w) (hy : ∀ i, y i < 2^w)
    (hu : ∀ i, u i < 2^w) (hv : ∀ i, v i < 2^w)
    (eq : output h w x y = output h w u v) : x = u ∧ y = v := by
  apply pack_inj hk hx hy hu hv
  funext i
  exact (layout_output _ _ i).symm.trans ((congrFun eq _).trans (layout_output _ _ i))

end Fourier.CliffordT.Boolean.Arithmetic.Transfer

namespace Fourier.CliffordT.Boolean
variable {n m : ℕ}

theorem front_scalar {gs : Circuit n} {x z : Bits n} {u : ℂ}
    (col : eval gs (EuclideanSpace.basisFun _ ℂ x) = u • EuclideanSpace.basisFun _ ℂ z)
    (c : ℕ) (y : Bits m) :
    eval (onFront c m gs) (EuclideanSpace.basisFun _ ℂ (layout c x y)) =
      u • EuclideanSpace.basisFun _ ℂ (layout c z y) := by
  let f := front n c m
  have out : SameOutside f (layout c x y) (layout c z y) := front_out _ _ _
  ext b
  by_cases h : SameOutside f (layout c x y) b
  · have e : SameOutside f b (layout c z y) := fun i hi => (h i hi).symm.trans (out i hi)
    rw [onFront,eval_place,slice_basis f h,front_in,col,PiLp.smul_apply,PiLp.smul_apply,
      EuclideanSpace.basisFun_apply,PiLp.single_apply,EuclideanSpace.basisFun_apply,
      PiLp.single_apply,if_congr (e.eq_iff f) rfl rfl,show layout c z y ∘ f = z from front_in _ _]
  · unfold SameOutside at h
    push Not at h
    obtain ⟨j,hj,ne⟩ := h
    have e : ¬∃ i, f i = j := by simpa using hj
    have diff : b ≠ layout c z y := fun eq => ne ((out j e).trans (congrFun eq j).symm)
    rw [onFront,column_outside _ _ _ _ _ e ne,PiLp.smul_apply,EuclideanSpace.basisFun_apply,
      PiLp.single_apply,if_neg diff,smul_zero]

end Fourier.CliffordT.Boolean
