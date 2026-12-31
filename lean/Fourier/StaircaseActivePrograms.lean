import Fourier.StaircaseActiveDecodePrice

/-!
# The four Boolean programs for all live crossings

The calculations are uniform over the entire family of local labels.
Their cost is charged before the common scratch, selector and processor
are added by the socket compiler.
-/

noncomputable section
namespace Fourier.Staircase.Exchange.OpenRun.Padding.Active.Layer
open CliffordT DiagramWindow Budget Cauchy.Cuts FiniteExterior

variable {α : Type} {m u : ℕ} {a : Plan} (F : Layer α m a) (B : Setup m a u)

def sendIn (V : F.Valley) : (F.front B).Emits (F.ready B) :=
  let A := F.oldAccess B
  let image := encodeIn A.room A.prior (F.middle B) (A.left B) F.hit (F.starRead B)
  let bits := Input.Has.flags (f := F.mask) (image.change _ (by
    intro z i
    exact congrArg Bool.toNat (congrFun (V.write z).symm i)))
  mount a (2*m) B.depth (A.lists B) bits

def sendOut (P : F.Peak) : (F.front B).Emits (F.ready B) :=
  let A := F.oldAccess B
  let image := encodeOut A.room A.later (F.middle B) (A.right B)
  let bits := Input.Has.flags (f := F.mask) (image.change _ (by
    intro z i
    exact congrArg Bool.toNat (congrFun (P.write z).symm i)))
  mount a (2*m) B.depth (A.lists B) bits

def restoreIn (V : F.Valley) : (F.back B).Emits F.body :=
  let A := F.newAccess B
  let T := F.leftMap B
  let Y := T.valleyAxes A.room A.prior A.later F.mBound V.read V.horizontal
  let Z := Axes.recover (D := F.mid) A.room F.sign A.sign Y
  Z.field A.room (f := F.hit) (T.star A.room F.hit V.bit)

def restoreOut (P : F.Peak) : (F.back B).Emits F.body :=
  let A := F.newAccess B
  let T := F.rightMap B
  let Y := T.peakAxes A.room A.prior A.later F.mBound P.read P.horizontal
  let Z := Axes.recover (D := F.mid) A.room F.sign A.sign Y
  Z.field A.room (f := F.hit) ((F.back B).wire _ (fun _ => .inr ⟨false,P.bit⟩))

def assemble (en : (F.front B).Emits (F.ready B)) (de : (F.back B).Emits F.body) :
    Pair m (Port.Lists.wires a (2*m) B.depth) :=
  ⟨en.bound.choose,de.bound.choose⟩

theorem assembly (en : (F.front B).Emits (F.ready B)) (de : (F.back B).Emits F.body) :
    (F.assemble B en de).price ≤ (en.price+de.price)*u ∧
    ∀ z, (F.assemble B en de).maps (F.header z) (F.body z) (F.ready B z) := by
  rw [Nat.add_mul]
  exact ⟨Nat.add_le_add en.bound.choose_spec.1 de.bound.choose_spec.1,
    fun z => ⟨en.bound.choose_spec.2 z,de.bound.choose_spec.2 z⟩⟩

theorem pricesIn (V : F.Valley) :
    (F.sendIn B V).price = 12088 ∧ (F.restoreIn B V).price = 6667 := by
  constructor
  · let A := F.oldAccess B
    let image := encodeIn A.room A.prior (F.middle B) (A.left B) F.hit (F.starRead B)
    change (A.lists B).price + image.price + 1 = _
    unfold image
    rw [Access.lists_price,encodeIn_price,Access.left_price,A.prior_rows,A.prior_cols,
      show (F.middle B).rows.price = 6 from rfl,show (F.middle B).cols.price = 6 from rfl]
  · unfold restoreIn
    dsimp only
    let A := F.newAccess B
    let T := F.leftMap B
    let Y := T.valleyAxes A.room A.prior A.later F.mBound V.read V.horizontal
    rw [recover_price]
    change (T.star A.room F.hit V.bit).price + 2*(Y.rows.price+Y.cols.price)+9 = _
    unfold Y
    rw [Dictionary.valley_rows_price,Dictionary.valley_cols_price,Dictionary.star_price,
      Dictionary.weight]
    unfold T
    have keys : (F.leftMap B).keys.price = 1255 := (F.newAccess B).left_price B
    have mask : (F.leftMap B).mask.price = 1 := rfl
    simp only [keys,mask,Access.prior_rows,Access.prior_cols,Access.later_rows,Access.later_cols]

theorem pricesOut (P : F.Peak) :
    (F.sendOut B P).price = 11953 ∧ (F.restoreOut B P).price = 5280 := by
  constructor
  · let A := F.oldAccess B
    let image := encodeOut A.room A.later (F.middle B) (A.right B)
    change (A.lists B).price + image.price + 1 = _
    unfold image
    rw [Access.lists_price,encodeOut_price,Access.right_price,A.later_rows,A.later_cols,
      show (F.middle B).rows.price = 6 from rfl,show (F.middle B).cols.price = 6 from rfl]
  · unfold restoreOut
    dsimp only
    let A := F.newAccess B
    let T := F.rightMap B
    let Y := T.peakAxes A.room A.prior A.later F.mBound P.read P.horizontal
    rw [recover_price]
    change 1 + 2*(Y.rows.price+Y.cols.price)+9 = _
    unfold Y
    rw [Dictionary.peak_rows_price,Dictionary.peak_cols_price,Dictionary.weight]
    unfold T
    have keys : (F.rightMap B).keys.price = 1240 := (F.newAccess B).right_price B
    have mask : (F.rightMap B).mask.price = 1 := rfl
    simp only [keys,mask,Access.prior_rows,Access.prior_cols,Access.later_rows,Access.later_cols]

def enter (V : F.Valley) := F.assemble B (F.sendIn B V) (F.restoreIn B V)
def leave (P : F.Peak) := F.assemble B (F.sendOut B P) (F.restoreOut B P)

theorem valley_pair (V : F.Valley) :
    (F.enter B V).price ≤ 18755*u ∧
    ∀ z, (F.enter B V).maps (F.header z) (F.body z) (F.ready B z) := by
  have h := F.assembly B (F.sendIn B V) (F.restoreIn B V)
  rw [(F.pricesIn B V).1,(F.pricesIn B V).2] at h
  exact h

theorem peak_pair (P : F.Peak) :
    (F.leave B P).price ≤ 17233*u ∧
    ∀ z, (F.leave B P).maps (F.header z) (F.body z) (F.ready B z) := by
  have h := F.assembly B (F.sendOut B P) (F.restoreOut B P)
  rw [(F.pricesOut B P).1,(F.pricesOut B P).2] at h
  exact h

end Fourier.Staircase.Exchange.OpenRun.Padding.Active.Layer
