import Fourier.StaircaseSweepAddress
import Fourier.StaircaseSweepBundle

/-!
# The coarser partition by whole saved bands

The strip shapes are actual dyadic slices of the saved diagrams.
The public list includes empty slices. Only nonempty slices participate
in a meeting.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Layout
open Contents Contents.Reading Young Strip Cut.Axes RectangleSchedule.UnitGrid

variable {n b : ℕ} (D : Layout n b)

@[ext] structure Piece (c : Bool) where
  block : Fin (Bands.slots b)
  band : ℕ
  bounded : band < ranks (b/M)
  active : 0 < Bands.area (D.shape c block) band

namespace Piece
variable {D} {c : Bool} (A : D.Piece c)

def span := target D.file (c,A.block) (D.saved (c,A.block)) (D.selected _) A.band
def run := Run.ofSlots A.span
def shape : Shape A.run.size := diagram (D.shape c A.block) A.band

theorem positive : 0 < A.run.size := A.active
theorem starts : A.run.Inside A.run.lo := ⟨le_rfl,Nat.lt_add_of_pos_right A.positive⟩

theorem key (x : ℕ) (hx : A.run.Inside x) : current D.branch c x = A.band :=
  constant D.file (c,A.block) _ (D.selected _) A.band _ hx.1 hx.2

theorem recover (x : ℕ) (hx : A.run.Inside x) :
    ((physical D.file c).symm (⟨x,hx.2.trans_le A.run.bound⟩ : Fin n)).val / (b/M) = A.block.val := by
  let i : Fin A.run.size := ⟨x-A.run.lo,by obtain ⟨hl,hu⟩ := hx; unfold Run.hi at hu; omega⟩
  let j := place (D.shape c A.block) A.band i
  have eq : physical D.file c (Cut.Axes.position (n := n) (c,A.block) j) =
      ⟨x,hx.2.trans_le A.run.bound⟩ :=
    (translated D.file (c,A.block) _ (D.selected _) A.band i).trans
      (Fin.ext (Nat.add_sub_of_le hx.1))
  rw [← eq,Equiv.symm_apply_apply]
  have lt := j.isLt.trans_le (min_le_left (b/M) _)
  have pos : 0 < b/M := (Nat.zero_le _).trans_lt lt
  rw [Cut.Axes.position]
  simp only [Nat.mul_comm A.block.val,Nat.mul_add_div pos,Nat.div_eq_of_lt lt,Nat.add_zero]

theorem unique (B : D.Piece c) (x : ℕ) (hx : A.run.Inside x) (hy : B.run.Inside x) :
    A = B :=
  Piece.ext (Fin.ext ((A.recover x hx).symm.trans (B.recover x hy)))
    ((A.key x hx).symm.trans (B.key x hy))

theorem injective : Function.Injective (Piece.run (D := D) (c := c)) :=
  fun X Y eq => X.unique Y X.run.lo X.starts (eq ▸ X.starts)

end Piece

def coarse : Partition n where
  has c X := ∃ A : D.Piece c, X = A.run
  cover c i hi := by
    obtain ⟨y,r⟩ := (physical D.file c).surjective ⟨i,hi⟩
    obtain ⟨⟨e,x⟩,rfl,k,rfl⟩ := block_cover D.big D.fit c y
    obtain ⟨j,hj,u,rfl⟩ := Bands.locate (D.shape e x)
      (show count n (e,x) ≤ b/M from min_le_left _ _) k
    let A : D.Piece e := ⟨x,j,hj,(Nat.zero_le _).trans_lt u.isLt⟩
    have pos : A.run.lo + u.val = i := congrArg Fin.val
      ((translated D.file (e,x) _ (D.selected _) j u).symm.trans r)
    have cap : u.val < A.run.size := u.isLt
    exact ⟨A.run,⟨A,rfl⟩,by unfold Run.Inside Run.hi;omega⟩
  unique := by
    rintro c X Y ⟨A,rfl⟩ ⟨B,rfl⟩ i hx hy
    exact congrArg Piece.run (A.unique B i hx hy)

/-- Attach the genuine shape to a physical run without retaining the
spatial address in the gate register. -/
def label (c : Bool) (X : Run n) (h : D.coarse.has c X) : Shape X.size :=
  cast (congrArg (fun U : Run n => Shape U.size) h.choose_spec.symm) h.choose.shape

theorem label_at {c : Bool} (A : D.Piece c) (h : D.coarse.has c A.run) :
    D.label c A.run h = A.shape := by
  have transport (B : D.Piece c) (e : B.run = A.run) :
      cast (congrArg (fun U : Run n => Shape U.size) e) B.shape = A.shape := by
    obtain rfl := Piece.injective e
    rfl
  exact transport h.choose h.choose_spec.symm

theorem whole_strict : D.coarse.Whole D.branch.keys.before := by
  rintro _ _ ⟨X,rfl⟩ ⟨Y,rfl⟩ i j l k xi yj xl yk
  have a : D.branch.keys.row i = D.branch.keys.row l :=
    (X.key i xi).trans (X.key l xl).symm
  have b : D.branch.keys.col j = D.branch.keys.col k :=
    (Y.key j yj).trans (Y.key k yk).symm
  have hi := xi.2.trans_le X.run.bound
  have hj := yj.2.trans_le Y.run.bound
  have hl := xl.2.trans_le X.run.bound
  have hk := yk.2.trans_le Y.run.bound
  simp only [Cut.Keys.before,List.mem_filter,RectangleSchedule.mem_cells,hi,hj,hl,hk,Cut.Keys.first,a,b]

theorem whole_weak : D.coarse.Whole D.branch.keys.after := by
  rintro _ _ ⟨X,rfl⟩ ⟨Y,rfl⟩ i j l k xi yj xl yk
  have a : D.branch.keys.row i = D.branch.keys.row l :=
    (X.key i xi).trans (X.key l xl).symm
  have b : D.branch.keys.col j = D.branch.keys.col k :=
    (Y.key j yj).trans (Y.key k yk).symm
  have hi := xi.2.trans_le X.run.bound
  have hj := yj.2.trans_le Y.run.bound
  have hl := xl.2.trans_le X.run.bound
  have hk := yk.2.trans_le Y.run.bound
  simp only [Cut.Keys.after,List.mem_filter,RectangleSchedule.mem_cells,hi,hj,hl,hk,Cut.Keys.first,a,b]

end Fourier.Staircase.Sweep.Layout
