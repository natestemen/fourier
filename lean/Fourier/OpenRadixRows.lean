import Fourier.OpenRadix

/-!
# The chronological row shuffles as one permutation per row

At a column, adjoining the old row permutations to the placement
choices gives a permutation of every enlarged row. The pending
column permutation is carried separately. The equations hold as
signed complex amplitudes on the original assignment support.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.Geometry.Shuffle
open Young Contents Strip DiagramWindow InputStrip Edge
open scoped Fourier.RectangleSchedule.Geometry.Shuffle
variable {n k h i r q j : ℕ} {g : Geometry} (s : g.Opposite r q)

def rowPerms (g : Geometry) (f : ℕ → ℕ) :=
  family (fun i => perm (g.sign (row i)) (f i))

def draws (x : g.ColumnStart r q j) (hj : j < q) (i : ℕ) (hi : i ≤ r) : State :=
  ⟨(x.stage s hj i hi).Index,fun z => (x.draw s hj i hi z : ℂ)⟩

def draw_step (x : g.ColumnStart r q j) (hj : j < q) (hi : i < r) :
    draws s x hj (i+1) hi ≃ₛ
      draws s x hj i hi.le ⊗ₛ star (g.sign (row i)) (x.oldLength i) (x.active i) := by
  let f := (x.stage s hj i hi.le).Index × Placement (x.oldLength i) (x.active i)
  refine ⟨Equiv.refl f,fun z => ?_⟩
  let a : f := z
  change (x.draw s hj i hi.le a.1 : ℂ) * (a.2.weight (g.sign (row i)) : ℂ) =
    ((a.2.weight (g.sign (row i)) * x.draw s hj i hi.le a.1 : ℝ) : ℂ)
  rw [Complex.ofReal_mul,mul_comm]

def grow (x : g.ColumnStart r q j) (hj : j < q) (i : ℕ) (hi : i ≤ r) :
    draws s x hj i hi ⊗ₛ rowPerms g x.oldLength i ≃ₛ rowPerms g x.active i := by
  induction i with
  | zero =>
    have h : draws s x hj 0 hi = unit := by
      change (⟨Unit,fun _ => ((1 : ℝ) : ℂ)⟩ : State) = unit
      simp [unit]
    rw [h]
    exact (Wiring.one _).trans (agree (fun _ t => (Nat.not_lt_zero _ t).elim))
  | succ i ih =>
    let f := fun u => perm (g.sign (row u)) (x.oldLength u)
    let z := fun u => perm (g.sign (row u)) (x.active u)
    exact ((draw_step s x hj hi).pair (snoc f i)).trans
      ((Wiring.interchange _ _ _ _).trans
        (((ih (Nat.le_of_lt hi)).pair (insert (g.sign (row i)) (x.hit hi))).trans (snoc z i).symm))

def column (g : Geometry) (j : ℕ) : State :=
  perm (g.sign (col j)) (g.capacity (col j))

def column_samples (x : g.ColumnStart r q j) (hj : j < q) :
    support (x.assignment s hj) ≃ₛ draws s x hj r le_rfl ⊗ₛ column g j := by
  refine (samples (x.sampler s hj)).trans ⟨Equiv.refl (x.Choices s hj),fun z => ?_⟩
  let a : x.Choices s hj := z
  change (x.draw s hj r le_rfl a.1 : ℂ) *
    ((g.sign (col j)).character a.2 / Law.root (g.capacity (col j))) = (x.weight s hj a : ℂ)
  rw [ColumnStart.weight,Complex.ofReal_mul,Complex.ofReal_div]
  rfl

def promote (x : g.ColumnStart r q j) (hj : j < q) :
    support (x.assignment s hj) ⊗ₛ rowPerms g x.oldLength r ≃ₛ
      rowPerms g x.active r ⊗ₛ column g j := by
  refine ((column_samples s x hj).pair (Wiring.refl _)).trans ?_
  exact (Wiring.assoc _ _ _).trans
    (((Wiring.refl _).pair (Wiring.swap _ _)).trans
      ((Wiring.assoc _ _ _).symm.trans ((grow s x hj r le_rfl).pair (Wiring.refl _))))

def rowBlock (x : g.Seam r q j) :=
  rowPerms g (fun i => x.level (i+1) - x.level i) r

def resize (e : n = k) (v : Young.Cut.Mask n h → ℂ) : support (rebase e v) ≃ₛ support v := by
  subst k
  exact Wiring.refl _

def next (x : g.Seam r q j) (hj : j < q) :
    support (firstMask s hj x) ⊗ₛ rowBlock x ≃ₛ
      rowBlock (following s hj x) ⊗ₛ column g j := by
  let y := g.openSeam r hj x
  have shape : y.oldLength = fun i => x.level (i+1) - x.level i := by
    funext i
    rw [show y = _ from rfl,ColumnStart.oldLength,x.row_shapes hj];rfl
  have after : rowPerms g y.active r ≃ₛ rowBlock (following s hj x) := by
    unfold rowBlock rowPerms
    apply agree
    intro i h
    dsimp only
    rw [Seam.level_next s x hj h,Seam.level_next s x hj h.le,
      ColumnStart.count,Nat.add_sub_cancel_left]
  have base : rowBlock x = rowPerms g y.oldLength r := by rw [shape];rfl
  rw [base]
  exact ((resize (y.rank_eq hj) (y.assignment s hj)).pair (Wiring.refl _)).trans
    ((promote s y hj).trans (after.pair (Wiring.refl _)))

end Fourier.RectangleSchedule.Geometry.Shuffle
