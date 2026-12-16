import Fourier.FrontierUnitary

/-!
# Binary tables and signed strip chains at the outer cuts

With both exterior diagrams empty, the initial cut is exactly a
binary table with the given margins. At the far cut the diagrams
read in the two directions give signed strip chains with the same
last shape. These descriptions include the empty rectangle.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.Geometry

open Edge Young.StripSeed

variable {g : Geometry} {r q i j : ℕ}

private theorem row_at {m : ℕ} (hi : i < m) : (rows m)[i]? = some (row (m-1-i)) := by
  have hm : i < (rows m).length := by simpa [rows] using hi
  rw [List.getElem?_eq_getElem hm]
  simp [rows, List.getElem_reverse, List.getElem_range]

private theorem col_at {m : ℕ} (hi : i < m) : (cols m)[i]? = some (col i) := by
  have hm : i < (cols m).length := by simpa [cols] using hi
  rw [List.getElem?_eq_getElem hm]
  simp [cols, List.getElem_range]

private theorem in_row (q : ℕ) (hi : i < r) :
    (initial r q)[i]? = some (row (r-1-i)) := by
  rw [initial,List.getElem?_append_left (by simpa [rows] using hi),row_at hi]

private theorem in_col (r : ℕ) (hj : j < q) :
    (initial r q)[r+j]? = some (col j) := by
  rw [initial,List.getElem?_append_right (by simp [rows])]
  simpa [rows] using col_at hj

private theorem out_col (r : ℕ) (hj : j < q) : (finalPath r q)[j]? = some (col j) := by
  rw [finalPath,List.getElem?_append_left (by simpa [cols] using hj),col_at hj]

private theorem out_row (q : ℕ) (hi : i < r) :
    (finalPath r q)[q+(r-1-i)]? = some (row i) := by
  rw [finalPath,List.getElem?_append_right (by simp [cols])]
  have he := row_at (show r-1-i < r by omega)
  rw [show r-1-(r-1-i) = i by omega] at he
  simpa [cols] using he

theorem empty_table (x : g.Cut (initial r q) (cells r q)) (l : g.left = ⊥) (u : g.right = ⊥)
    (i : ℕ) : x.shape i = ⊥ := by
  by_cases hi : i ≤ r
  · induction i with
    | zero => rw [x.start,l]
    | succ i ih =>
      have d := (x.link i _ (in_row q (show i < r from hi))).1.le
      exact le_bot_iff.mp (d.trans_eq (ih (by omega)))
  · have h (j : ℕ) (hj : j ≤ q) : x.shape (r+(q-j)) = ⊥ := by
      induction j with
      | zero =>
        rw [Nat.sub_zero, x.finish _ (by simp [initial,rows,cols]),u]
      | succ j ih =>
        have d := (x.link _ _ (in_col r (show q-(j+1) < q by omega))).1.le
        rw [show r+(q-(j+1))+1 = r+(q-j) by omega] at d
        exact le_bot_iff.mp (d.trans_eq (ih (by omega)))
    by_cases endp : i ≤ r+q
    · simpa only [show r+(q-(r+q-i)) = i by omega] using h (r+q-i) (by omega)
    · rw [x.finish _ (by simp [initial,rows,cols]; omega),u]

abbrev Table (g : Geometry) (r q : ℕ) :=
  {T : BitTable (cells r q) //
    (∀ i < r, pending Prod.fst i T = g.capacity (row i)) ∧
    ∀ j < q, pending Prod.snd j T = g.capacity (col j)}

private theorem flat (s : Strip.Orientation) : Valid s ⊥ ⊥ := by
  cases s <;> exact ⟨le_rfl, fun _ _ _ h => (YoungDiagram.notMem_bot _ h).elim⟩


/-- No exterior shape choices remain at the input of a closed sweep. -/
def tableEquiv (l : g.left = ⊥) (u : g.right = ⊥) (r q : ℕ) :
    g.Cut (initial r q) (cells r q) ≃ g.Table r q where
  toFun x := by
    refine ⟨x.bits,?_,?_⟩
    · intro i hi
      have edge := in_row q (show r-1-i < r by omega)
      rw [show r-1-(r-1-i) = i by omega] at edge
      have hz := (x.link _ _ edge).2
      rw [empty_table x l u, empty_table x l u] at hz
      exact Nat.add_left_cancel hz
    · intro j hj
      have hz := (x.link _ _ (in_col r hj)).2
      rw [empty_table x l u, empty_table x l u] at hz
      exact Nat.add_left_cancel hz
  invFun T := {
    bits := T.val
    shape _ := ⊥
    start := l.symm
    finish _ _ := u.symm
    link := by
      intro i e he
      have hn := List.mem_of_getElem? he
      simp only [initial,rows,cols,List.mem_append,List.mem_reverse,List.mem_map,List.mem_range] at hn
      rcases hn with ⟨t,ht,rfl⟩ | ⟨t,ht,rfl⟩
      · exact ⟨flat _,congrArg ((⊥ : YoungDiagram).card + ·) (T.property.1 t ht)⟩
      · exact ⟨flat _,congrArg ((⊥ : YoungDiagram).card + ·) (T.property.2 t ht)⟩ }
  left_inv x := Cut.ext rfl (funext fun i => (empty_table x l u i).symm)
  right_inv _ := rfl

/-- The shape past the last index is held constant. -/
structure Chain (g : Geometry) (start : YoungDiagram) (axis : ℕ → Edge) (n : ℕ) where
  shape : ℕ → YoungDiagram
  root : shape 0 = start
  tail : ∀ i, n ≤ i → shape i = shape n
  strip : ∀ i < n, Valid (g.sign (axis i)) (shape i) (shape (i+1)) ∧
    (shape (i+1)).card = (shape i).card + g.capacity (axis i)

structure Both (g : Geometry) (r q : ℕ) where
  image : g.Chain g.right row r
  domain : g.Chain g.left col q
  tip : image.shape r = domain.shape q

@[ext] theorem Both.ext {x y : g.Both r q} (i : x.image.shape = y.image.shape)
    (d : x.domain.shape = y.domain.shape) : x = y := by
  rcases x with ⟨⟨_,_,_,_⟩,⟨_,_,_,_⟩,_⟩
  rcases y with ⟨⟨_,_,_,_⟩,⟨_,_,_,_⟩,_⟩
  congr

@[simp] theorem no_pending (T : BitTable []) (axis : Cell → ℕ) (i : ℕ) :
    pending axis i T = 0 := by simp [pending]

def chains (x : g.Cut (finalPath r q) []) : g.Both r q where
  image := {
    shape i := x.shape (q+(r-i))
    root := x.finish _ (by simp [finalPath,rows,cols])
    tail := by intro i hi; simp [Nat.sub_eq_zero_of_le hi]
    strip := by
      intro i hi
      have h := x.link _ _ (out_row q hi)
      rw [show q+(r-1-i)+1 = q+(r-i) by omega, show r-1-i = r-(i+1) by omega] at h
      simpa only [Link,hits,no_pending,Nat.add_zero] using h }
  domain := {
    shape j := x.shape (min j q)
    root := by simpa using x.start
    tail := by intro j hj; simp [min_eq_right hj]
    strip := by
      intro j hj
      rw [min_eq_left hj.le, min_eq_left (show j+1 ≤ q from hj)]
      simpa only [Link,hits,no_pending,Nat.add_zero] using x.link _ _ (out_col r hj) }
  tip := by simp


def Both.path (x : g.Both r q) (i : ℕ) : YoungDiagram :=
  if i ≤ q then x.domain.shape i else x.image.shape (q+r-i)

theorem Both.domain_at (x : g.Both r q) (i : ℕ) :
    x.path (min i q) = x.domain.shape i := by
  rw [path, if_pos (min_le_right _ _)]
  rcases le_total i q with h | h
  · rw [min_eq_left h]
  · rw [min_eq_right h,x.domain.tail i h]

theorem Both.image_at (x : g.Both r q) (i : ℕ) :
    x.path (q+(r-i)) = x.image.shape i := by
  rw [path]
  split
  next h =>
    rw [show q+(r-i)=q by omega, x.image.tail i (by omega),x.tip]
  next h => rw [show q+r-(q+(r-i))=i by omega]

def cutOfChains (x : g.Both r q) : g.Cut (finalPath r q) [] where
  bits _ := false
  shape := x.path
  start := by simp [Both.path,x.domain.root]
  finish i hi := by
    simp only [finalPath,rows,cols,List.length_append,List.length_map,List.length_reverse,
      List.length_range] at hi
    rw [Both.path]
    split
    next h =>
      rw [show i=q by omega,← x.tip]
      exact (congrArg x.image.shape (show r=0 by omega)).trans x.image.root
    next => rw [Nat.sub_eq_zero_of_le hi,x.image.root]
  link := by
    intro i e he
    have hl : i < q+r := by
      have hi := (List.getElem?_eq_some_iff.mp he).choose
      simpa [finalPath,rows,cols] using hi
    by_cases hi : i < q
    · have eq := Option.some.inj (he.symm.trans (out_col r hi))
      subst e
      have str := x.domain.strip i hi
      simpa only [Link,hits,no_pending,Nat.add_zero,Both.path,if_pos hi.le,
        if_pos (show i+1 ≤ q from hi)] using str
    · let j := q+r-1-i
      have hj : j < r := by unfold j; omega
      have hf := out_row q hj
      rw [show q+(r-1-j)=i by unfold j; omega] at hf
      have eq := Option.some.inj (he.symm.trans hf)
      subst e
      have h₁ := x.image_at j
      have h₂ := x.image_at (j+1)
      rw [show q+(r-j)=i+1 by unfold j; omega] at h₁
      rw [show q+(r-(j+1))=i by unfold j; omega] at h₂
      rw [h₁,h₂]
      simpa only [Link,hits,no_pending,Nat.add_zero] using x.image.strip j hj

/-- The terminal cut has no pending table and exactly two incident
strip chains, read in opposite directions along the same path. -/
def chainsEquiv (g : Geometry) (r q : ℕ) : g.Cut (finalPath r q) [] ≃ g.Both r q where
  toFun := chains
  invFun := cutOfChains
  left_inv x := by
    apply Cut.ext (no_table_left _ _)
    funext i
    change (chains x).path i = x.shape i
    simp only [Both.path, chains]
    split
    next hi => rw [min_eq_left hi]
    next hi =>
      by_cases e : i ≤ q+r
      · rw [show q+(r-(q+r-i))=i by omega]
      · rw [Nat.sub_eq_zero_of_le (show q+r ≤ i by omega), Nat.sub_zero,
          x.finish (q+r) (by simp [finalPath,rows,cols]),
          x.finish i (by simp [finalPath,rows,cols]; omega)]
  right_inv x := Both.ext (funext (x.image_at)) (funext (x.domain_at))


instance finiteBoth (g : Geometry) (r q : ℕ) : Fintype (g.Both r q) :=
  Fintype.ofEquiv _ (chainsEquiv g r q)

variable (signs : g.Opposite r q) (l : g.left = ⊥) (u : g.right = ⊥)

/-- The signed minor circuit between the actual binary-table and
two-chain spaces. Both run lengths may be zero. -/
def closedRectangle (signs : g.Opposite r q) (l : g.left = ⊥) (u : g.right = ⊥) :
    (g.Table r q → ℂ) ≃ₗ[ℂ] (g.Both r q → ℂ) :=
  (LinearEquiv.funCongrLeft ℂ ℂ (tableEquiv l u r q)).trans
    ((rectangle signs).trans (LinearEquiv.funCongrLeft ℂ ℂ (chainsEquiv g r q).symm))

theorem closed_unitary (x y : g.Table r q → ℂ) :
    (∑ j, conj (closedRectangle signs l u x j) * closedRectangle signs l u y j) =
      ∑ i, conj (x i) * y i := by
  let x' := x ∘ tableEquiv l u r q
  let y' := y ∘ tableEquiv l u r q
  calc
    _ = ∑ j, conj (rectangle signs x' j) * rectangle signs y' j :=
      Equiv.sum_comp (chainsEquiv g r q).symm
        (fun j => conj (rectangle signs x' j) * rectangle signs y' j)
    _ = ∑ i, conj (x' i) * y' i := rectangle_unitary signs _ _
    _ = _ := Equiv.sum_comp (tableEquiv l u r q) (fun i => conj (x i) * y i)

end Fourier.RectangleSchedule.Geometry
