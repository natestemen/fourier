import Fourier.StaircaseCauchyDictionary

/-!
# Acceptance and sign from the two physical root totals

The bit immediately before the sign enables the rotation. In particular
left launches and private misses can use the same circuit with this bit
clear. On a right hit the transition amplitude on the unchanged target
bit is the cosine, and the flipped amplitude is the sine.
-/

noncomputable section
namespace Fourier.Staircase.Cauchy
open CliffordT CliffordT.Boolean CliffordT.Boolean.Arithmetic Compare Cordic
open FiniteExterior Fmm Fmm.Rect Exterior.Batch
open Particle.Offer (fields neg count)
variable {a : Plan} {n h g : ℕ} {X Y : Type} [Fintype X] [Fintype Y]
    [DecidableEq X] [DecidableEq Y] (S : Strict a X Y)
    (s : Fmm.Offer.Selection n a.d g) {R C : Dictionary h a.d}

def flag (a : Plan) (s : Fmm.Offer.Selection n a.d g) (R C : Dictionary h a.d) (x : Bits n) :=
  Ratio.angle (((s.fields x).token a R C).bits a ∘ fields a)

def minus (a : Plan) (s : Fmm.Offer.Selection n a.d g) (R C : Dictionary h a.d) (x : Bits n) :=
  ((s.fields x).token a R C).bits a (neg a)

private theorem active {b : ℕ} (x y : Bits b) (u v : Bool) :
    (Fmm.Offer.pack x y u v ∘ Fin.castSucc) (Fin.last (b+b)) = u := by
  have last : Fin.last (b+b) = Fin.natAdd (b+b) (0 : Fin 1) := Fin.ext rfl
  change Fmm.Offer.pack x y u v ((Fin.last (b+b)).castAdd 1) = _
  rw [Fmm.Offer.pack,Fin.append_left,last,Fin.append_right]

private theorem negative {b : ℕ} (x y : Bits b) (u v : Bool) :
    Fmm.Offer.pack x y u v (Fin.last (b+b+1)) = v := by
  change Fmm.Offer.pack x y u v (Fin.natAdd (b+b+1) (0 : Fin 1)) = _
  rw [Fmm.Offer.pack,Fin.append_right]

private theorem left {b : ℕ} (x y : Bits b) (u v : Bool) :
    (Fmm.Offer.pack x y u v ∘ Fin.castSucc) ∘ Ratio.digit false = x := by
  funext i
  change Fmm.Offer.pack x y u v (((i.castAdd b).castAdd 1).castAdd 1) = _
  rw [Fmm.Offer.pack,Fin.append_left,Fin.append_left,Fin.append_left]

private theorem right {b : ℕ} (x y : Bits b) (u v : Bool) :
    (Fmm.Offer.pack x y u v ∘ Fin.castSucc) ∘ Ratio.digit true = y := by
  funext i
  have e : Ratio.digit true i = (Fin.natAdd b i).castAdd 1 := by
    simp [Ratio.digit,Fin.ext_iff,add_comm]
  rw [Function.comp_apply,e]
  change Fmm.Offer.pack x y u v (((Fin.natAdd b i).castAdd 1).castAdd 1) = _
  rw [Fmm.Offer.pack,Fin.append_left,Fin.append_left,Fin.append_right]

private theorem readActive (a : Plan) (v : Fmm.Offer.Token) :
    (v.bits a ∘ fields a) (Fin.last (count a + count a)) = v.active :=
  active (Digit.binary (count a) v.numerator) (Digit.binary (count a) v.denominator)
    v.active v.negative

private theorem readMinus (a : Plan) (v : Fmm.Offer.Token) :
    v.bits a (neg a) = v.negative :=
  negative (Digit.binary (count a) v.numerator) (Digit.binary (count a) v.denominator)
    v.active v.negative

private theorem readAngle (a : Plan) (v : Fmm.Offer.Token)
    (l : v.numerator < 2^count a) (r : v.denominator < 2^count a) :
    Ratio.angle (v.bits a ∘ fields a) = desired v.active v.numerator v.denominator := by
  have lh : (v.bits a ∘ fields a) ∘ Ratio.digit false = Digit.binary (count a) v.numerator :=
    left _ (Digit.binary (count a) v.denominator) v.active v.negative
  have rh : (v.bits a ∘ fields a) ∘ Ratio.digit true = Digit.binary (count a) v.denominator :=
    right (Digit.binary (count a) v.numerator) _ v.active v.negative
  rw [Ratio.angle,readActive,lh,rh,Digit.binary_value _ _ l,Digit.binary_value _ _ r]

theorem disabled (x : Bits n) (off : (s.fields x).enabled = false) :
    flag a s R C x = 0 ∧ minus a s R C x = false := by
  unfold flag minus
  rw [Ratio.angle,readActive,readMinus]
  simp [Fmm.Offer.Request.token,Fmm.Offer.form,off,desired]

def hit (a : Plan) (S : Strict a X Y) (i : X) (j : Option Y) : Fmm.Offer.Request a.d :=
  ⟨S.rowLabel i,S.colLabel j,Tag.number (S.geom.common i j),true⟩

theorem bottom_fits (i : X) (j : Option Y) : S.flagBottom i j < 2^count a := by
  have e := (distance_bound (S.x_grid i) (S.geom.valid i j)).2
  change distance (S.x i) (S.geom.y j) < 2^(a.d+1) at e
  have h := Nat.mul_lt_mul_of_lt_of_lt e e
  have b := Nat.mul_lt_mul_of_pos_left h (Nat.two_pow_pos (a.b+9+a.B+a.B))
  rw [← pow_add, ← pow_add] at b
  exact b.trans_le (Nat.pow_le_pow_right (by decide)
    (by unfold count Operands.digits Plan.R; omega))

variable {S} (tab : Loaded S R C)

include tab in
theorem hit_fields (i : X) (j : Option Y) :
    (hit a S i j).token a R C = ⟨S.flagTop (S.geom.common i j) i j,
      S.flagBottom i j,true,Tag.negative (S.geom.common i j)⟩ := by
  obtain ⟨_,p⟩ := tab.row
  obtain ⟨_,q⟩ := tab.col
  have u : value (S.rowLabel i ∘ Fin.castSucc) = S.x i := by
    change value (Rect.code _ (S.x i) false ∘ Fin.castSucc) = _
    rw [code_low,Digit.binary_value _ _ (S.x_grid i)]
  have v : value (S.colLabel j ∘ Fin.castSucc) = (S.geom.y j).getD 0 := by
    change value (Rect.code _ _ _ ∘ Fin.castSucc) = _
    rw [code_low,Digit.binary_value _ _ (S.column_grid j)]
  have w : S.colLabel j (Fin.last a.d) = (S.geom.y j).isNone := by
    change Rect.code _ _ _ _ = _
    simp [Rect.code]
  have gap : (if (S.geom.y j).isNone then 1 else
      distance (S.x i) (some ((S.geom.y j).getD 0))) = distance (S.x i) (S.geom.y j) := by
    cases S.geom.y j <;> rfl
  have sign : decide (S.x i < (S.geom.y j).getD 0) = Tag.negative (S.geom.common i j) :=
    GapTape.negative (S.geom.common_match i j)
  simp only [hit,Fmm.Offer.Request.token,Fmm.Offer.form,u,v,w,gap,Bool.true_and,
    DictionarySpec.row_root S p,DictionarySpec.col_root S q,sign]
  rfl

include tab in
theorem hit_angle {i : X} {j : Option Y} {x : Bits n} (hx : s.fields x = hit a S i j) :
    Fmm.Gate.Close a (flag a s R C x)
      (Real.arccos (S.geom.accept (S.geom.common i j) i j)) ∧
      minus a s R C x = Tag.negative (S.geom.common i j) := by
  have valid := S.geom.common_match i j
  have top := (S.flag_active valid).trans (bottom_fits S i j)
  unfold flag minus
  rw [hx,hit_fields tab,readMinus,readAngle a _ top (bottom_fits S i j)]
  refine ⟨?_,rfl⟩
  rw [Fmm.Gate.Close,Real.sin_arccos,Real.cos_arccos
    (by linarith [S.geom.accept_nonneg (S.geom.common i j) i j])
    (by linarith [S.geom.accept_bound S.orthogonal.1 valid])]
  exact S.flag_angle valid

end Fourier.Staircase.Cauchy
