import Fourier.StaircaseSweepWhole

/-!
# The run partition in a complete saved file

Both coordinates of each physical run are recovered from its original
label. The sorting permutation determines its block, the grouped key
determines its band and the filling determines its row or column number.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep
open Contents Contents.Reading Strip Carrier.Circuit RectangleSchedule.UnitGrid
open Cut.Axes

variable {n b : ℕ}

def directions (d : Orientation) : Bands.Bank.Directions (Key b) := fun p _ => sign d p.1

theorem horizontal_first (b : ℕ) : directions (b := b) .horizontal = Cut.Axes.before := by
  funext p j
  cases p with
  | mk c i => cases c <;> rfl

theorem vertical_last (b : ℕ) : directions (b := b) .vertical = Cut.Axes.after := by
  funext p j
  cases p with
  | mk c i => cases c <;> rfl

structure Layout (n b : ℕ) where
  big : M ≤ b
  fit : n ≤ b
  file : File n b
  full : ∀ p, ∃ a, file p = some a

namespace Layout

variable (D : Layout n b)

def saved (p : Key b) : Index (count n p) := (D.full p).choose

theorem selected (p : Key b) : D.file p = some (D.saved p) := (D.full p).choose_spec

def shape (c : Bool) (x : Fin (Bands.slots b)) := (D.saved (c,x)).1

abbrev branch := Cut.Axes.branch D.file

/-- A physical run name has no auxiliary tableau or padding coordinate. -/
@[ext] structure Address (d : Orientation) (c : Bool) where
  block : Fin (Bands.slots b)
  band : ℕ
  lineNo : ℕ
  bounded : band < ranks (b/M)
  active : 0 < Reading.length (sign d c) (diagram (D.shape c block) band).val lineNo

namespace Address
variable {D} {d : Orientation} {c : Bool} (A : D.Address d c)

def span := target D.file (c,A.block) (D.saved (c,A.block)) (D.selected _) A.band
def strip := diagram (D.shape c A.block) A.band
def interval := Cut.Axes.line A.span A.strip (sign d c) A.lineNo
def run := Run.ofSlots A.interval

theorem positive : 0 < A.run.size := A.active

def sample (x : ℕ) (h : A.run.Inside x) : Fin A.run.size :=
  ⟨x-A.run.lo,by obtain ⟨hl,hu⟩ := h;unfold Run.hi at hu;omega⟩

theorem at_sample (x : ℕ) (h : A.run.Inside x) :
    (point A.interval (A.sample x h)).val = x := Nat.add_sub_of_le h.1

def source (i : Fin A.run.size) : Fin n :=
  position (c,A.block) (place (D.shape c A.block) A.band
    ((Reading.run (sign d c) A.strip A.lineNo).slot i))

theorem sorted (i : Fin A.run.size) :
    physical D.file c (A.source i) = point A.interval i := by
  rw [interval,line_point]
  exact translated D.file (c,A.block) _ (D.selected _) A.band ((Reading.run (sign d c) A.strip A.lineNo).slot i)

theorem source_key (i : Fin A.run.size) : keyOf D.file c (A.source i) = A.band :=
  keyOf_band D.file _ _ (D.selected _) A.band _

theorem key (x : ℕ) (hx : A.run.Inside x) : current D.branch c x = A.band := by
  let i := A.sample x hx
  have eq : x = (physical D.file c (A.source i)).val :=
    ((congrArg Fin.val (A.sorted i)).trans (A.at_sample x hx)).symm
  rw [eq]
  apply Eq.trans _ (A.source_key i)
  cases c
  · exact Cut.sorted_row _ _ _
  · exact Cut.sorted_col _ _ _

theorem block_at (i : Fin A.run.size) : (A.source i).val / (b/M) = A.block.val := by
  have inBlock (t : Fin (count n (c,A.block))) :
      (position (n := n) (c,A.block) t).val / (b/M) = A.block.val := by
    have lt := t.isLt.trans_le (min_le_left (b/M) _)
    have pos : 0 < b/M := (Nat.zero_le _).trans_lt lt
    rw [Cut.Axes.position]
    simp only [Nat.mul_comm A.block.val,Nat.mul_add_div pos,Nat.div_eq_of_lt lt,Nat.add_zero]
  exact inBlock _

private theorem unique_line {m : ℕ} (S : Shape m) (s : Orientation) (i j : ℕ)
    (u : Fin (Reading.length s S.val i)) (v : Fin (Reading.length s S.val j))
    (eq : ((Reading.run s S i).slot u).val = ((Reading.run s S j).slot v).val) : i = j := by
  have h := congrArg (fun t => Reading.line s ((seed s S).box t)) (Fin.ext eq)
  simpa only [run_box,line_cell] using h

theorem unique (B : D.Address d c) (x : ℕ) (hx : A.run.Inside x) (hy : B.run.Inside x) :
    A = B := by
  have eq : A.source (A.sample x hx) = B.source (B.sample x hy) := by
    apply (physical D.file c).injective
    rw [A.sorted,B.sorted]
    exact Fin.ext ((A.at_sample x hx).trans (B.at_sample x hy).symm)
  have block : A.block = B.block := Fin.ext (by rw [← A.block_at (A.sample x hx),
    ← B.block_at (B.sample x hy),eq])
  have band : A.band = B.band := (A.key _ hx).symm.trans (B.key _ hy)
  rcases A with ⟨i,j,t,h₁,p⟩
  rcases B with ⟨l,k,u,h₂,q⟩
  change i = l at block
  change j = k at band
  subst l k
  refine Address.ext ?_ ?_ ?_
  · rfl
  · rfl
  have vals := congrArg Fin.val eq
  simp only [source,Cut.Axes.position,place,Reading.slot,Nat.add_right_inj] at vals
  exact unique_line (diagram (D.shape c i) j) (sign d c) t u _ _ vals

end Address

variable (d : Orientation)

def partition : Partition n where
  has c U := ∃ A : D.Address d c, U = A.run
  cover c i hi := by
    obtain ⟨⟨e,x⟩,rfl,a,ha,j,hj,t,l,eq⟩ :=
      Cut.Axes.cover D.big D.fit D.file D.full (directions d) c ⟨i,hi⟩
    have eq' : a = D.saved (e,x) := Option.some.inj (ha.symm.trans (D.selected _))
    subst a
    let A : D.Address d e := ⟨x,j,t,hj,(Nat.zero_le _).trans_lt l.isLt⟩
    have pos : A.run.lo + l.val = i := congrArg Fin.val eq
    have cap : l.val < A.run.size := l.isLt
    exact ⟨A.run,⟨A,rfl⟩,by unfold Run.Inside Run.hi;omega⟩
  unique := by
    rintro c X Y ⟨A,rfl⟩ ⟨B,rfl⟩ i hx hy
    exact congrArg Address.run (A.unique B i hx hy)

end Layout
end Fourier.Staircase.Sweep
