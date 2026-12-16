import Fourier.OpenPair

/-!
# The pending part of an open rectangle

At a straight seam the future depends on the matching bits and the
unconsumed chain only. The reverse of one signed strip and the physical
row placements specify its recursion. No intermediate choice of a
completed chain affects the incoming wave.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry
open Contents Strip Young Young.StripSeed DiagramWindow Edge
variable {g : Geometry} {m n k i r q j : ℕ}

namespace ColumnStart

/-- Pull a fixed left vector back through the incoming strip. -/
def pull {A : Shape m} {B : Shape n} {s : Orientation}
    (start : m ≤ n) (v : Valid s A.val B.val) (z : Root) :
    {u : ColumnInput A n // u.Separated ∧
      u.mass = (∑ T : Tableau B, conj (u.eval s T) * u.eval s T) ∧
      ∀ T : Tableau B, u.eval s T = z n ⟨B,T⟩} := by
  let k := n-m
  have h : n = m+k := (Nat.add_sub_of_le start).symm
  clear_value k
  subst n
  let Q := Classical.choice (tableau_nonempty A)
  let w := fun T : Tableau B => z _ ⟨B,T⟩
  refine ⟨Young.Cut.loadStrip v Q w,Young.Cut.load_separated v Q w,?_,
    Young.Cut.load_eval v Q w⟩
  simp_rw [Young.Cut.load_eval]
  exact Young.Cut.load_mass v Q w

variable (x : g.ColumnStart r q j) (signs : g.Opposite r q) (hj : j < q) (z : Root)

def liftRoot : x.Corner :=
  (pull (A := x.oldShape 0) (B := x.liveShape) (s := g.sign (col j))
    (x.start hj) (x.liveLink hj).1 z).val

theorem lift_loaded : x.Loaded (x.liftRoot hj z) :=
  let a := pull (A := x.oldShape 0) (B := x.liveShape) (s := g.sign (col j))
    (x.start hj) (x.liveLink hj).1 z
  ⟨a.property.1,a.property.2.1⟩

theorem lift_eval (T : Tableau x.liveShape) :
    (x.liftRoot hj z).eval (g.sign (col j)) T = z x.live.card ⟨_,T⟩ :=
  (pull (A := x.oldShape 0) (B := x.liveShape) (s := g.sign (col j))
    (x.start hj) (x.liveLink hj).1 z).property.2.2 T

private theorem lookup_congr {a b c d : YoungDiagram} {s : Orientation}
    (ac : a = c) (bd : b = d)
    (h : a.card ≤ b.card) (v : Valid s a b) (h' : c.card ≤ d.card) (v' : Valid s c d)
    (T : Address) :
    HEq (lookupLaw (pull (A := ⟨a,rfl⟩) (B := ⟨b,rfl⟩) h v z).val T)
      (lookupLaw (pull (A := ⟨c,rfl⟩) (B := ⟨d,rfl⟩) h' v' z).val T) := by
  subst c d
  rfl

variable {x} {t : g.ColumnStart r q j}

theorem placements_congr (eq : x.bits = t.bits) {p : Law x.live.card} {p' : Law t.live.card}
    (e : HEq p p') (hi : i ≤ r) :
    HEq (x.placements hj p i hi) (t.placements hj p' i hi) := by
  induction i with
  | zero => exact e
  | succ i ih =>
    rw [placements,placements]
    exact Law.push_congr (old_card eq i) (count_congr eq i) (old_card eq (i+1))
      (active_congr eq i) (ih (by omega))

def assignAt (x : g.ColumnStart r q j) (T : Address) :=
  Law.mask (x.length_eq signs hj) (g.sign (col j))
    (x.placements hj (x.baseLaw (x.liftRoot hj z) T) r le_rfl)

theorem assign_congr (eq : x.bits = t.bits) (a : x.old 0 = t.old 0) (b : x.live = t.live)
    (T : Address) : HEq (assignAt signs hj z x T) (assignAt signs hj z t T) := by
  refine Law.mask_congr (old_card eq r) (placements_congr hj eq ?_ le_rfl)
  exact lookup_congr z a b (x.start hj) (x.liveLink hj).1 (t.start hj) (t.liveLink hj).1 T

end ColumnStart

variable (signs : g.Opposite r q) (z : Root)

def nextRoot (hj : j < q) (x : g.Seam r q j) (b : g.Slots j) : Root :=
  let X := g.openSeam r hj x
  fun n T => rebase (X.rank_eq hj) (ColumnStart.assignAt signs hj z X ⟨n,T⟩) b

def Seam.Ahead (x t : g.Seam r q j) : Prop :=
  x.bits = t.bits ∧ ∀ i, r+j ≤ i → x.shape i = t.shape i

private theorem cast_eq {m n m' k : ℕ} {v : Young.Cut.Mask m k → ℂ}
    {w : Young.Cut.Mask m' k → ℂ} (em : m = n) (em' : m' = n) (h : HEq v w) :
    rebase em v = rebase em' w := by
  subst m m'
  exact eq_of_heq h

theorem nextRoot_congr (hj : j < q) {x t : g.Seam r q j} (h : x.Ahead t) :
    nextRoot signs z hj x = nextRoot signs z hj t := by
  funext b n T
  refine congrFun (cast_eq _ _ (ColumnStart.assign_congr signs hj z
    (openSeam_bits_eq hj h.1) ?_ ?_ ⟨n,T⟩)) b
  · rw [ColumnStart.old,ColumnStart.old,openSeam_shape,openSeam_shape,h.2 _ (by omega)]
  · rw [ColumnStart.live,ColumnStart.live,openSeam_shape,openSeam_shape,h.2 _ (by omega)]

theorem following_ahead (hj : j < q) {x t : g.Seam r q j} (h : x.Ahead t)
    {y : g.Seam r q (j+1)} (e : Unchanged r (column r j) (g.openSeam r hj t) y) :
    (following signs hj x).Ahead y := by
  refine ⟨following_bits signs hj h.1 e, fun i hi => ?_⟩
  rw [← ((unchanged_column _ _).mp (following_unchanged signs hj x)).2 i (Or.inr (by omega)),
    ← ((unchanged_column _ _).mp e).2 i (Or.inr (by omega)),openSeam_shape,openSeam_shape,
    h.2 i (by omega)]

def openFuture : {j : ℕ} → j ≤ q → g.Seam r q j → g.Pending q j → Root
  | j, _, x, p =>
    if hj : j < q then
      let u := (g.joinMask hj).symm p
      nextRoot signs (openFuture hj (following signs hj x) u.1) hj x u.2
    else z
termination_by j _ _ _ => q-j
decreasing_by omega

theorem openFuture_end (x : g.Seam r q q) (p : g.Pending q q) :
    openFuture signs z le_rfl x p = z := by
  rw [openFuture,dif_neg (lt_irrefl q)]

theorem openFuture_first (hj : j < q) (x : g.Seam r q j) (a : g.Pending q (j+1))
    (b : g.Slots j) :
    openFuture signs z hj.le x (g.joinMask hj (a,b)) =
      nextRoot signs (openFuture signs z hj (following signs hj x) a) hj x b := by
  rw [openFuture,dif_pos hj,Equiv.symm_apply_apply]

theorem openFuture_eq {j : ℕ} (hj : j ≤ q) {x t : g.Seam r q j} (h : x.Ahead t) :
    openFuture signs z hj x = openFuture signs z hj t := by
  funext p
  by_cases lt : j < q
  · obtain ⟨⟨a,b⟩,rfl⟩ := (g.joinMask lt).surjective p
    rw [openFuture_first,openFuture_first,nextRoot_congr signs _ lt h,
      openFuture_eq (j := j+1) lt (following_ahead signs lt h (following_unchanged signs lt t))]
  · rw [openFuture,dif_neg lt,openFuture,dif_neg lt]
termination_by q-j
decreasing_by omega

theorem openFuture_step (hj : j < q) (x : g.Seam r q j) {y : g.Seam r q (j+1)}
    (e : Unchanged r (column r j) (g.openSeam r hj x) y)
    (a : g.Pending q (j+1)) (b : g.Slots j) :
    openFuture signs z hj.le x (g.joinMask hj (a,b)) =
      nextRoot signs (openFuture signs z hj y a) hj x b := by
  rw [openFuture_first,openFuture_eq signs z hj
    (following_ahead signs hj (x := x) ⟨rfl,fun _ _ => rfl⟩ e)]

end Fourier.RectangleSchedule.Geometry
