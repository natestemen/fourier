import Fourier.PanelVerticalCircuit

/-!
# Coverage of arbitrary physical vertical strips

Transposition preserves every frontier constraint and is bijective
on cuts. Every old physical tableau can be obtained by transposing
a horizontal one. The vertical vectors of the horizontal algorithm
therefore recover the original vertical amplitudes on every tableau.
-/

noncomputable section
open scoped Classical
namespace Fourier.Young.Cut.Panel.Gauge
open Contents DiagramWindow Strip StripSeed TransposeBranch RectangleSchedule
open RectangleSchedule.Geometry RectangleSchedule.Edge

variable {g h : Geometry} {q r : ℕ} {Z : Plan r} {a : Frontier} {cs : List RectangleSchedule.Cell}

@[simp] theorem twice (g : Geometry) : dual (dual g) = g := by
  have e : (fun i => dualSign (dualSign (g.sign i))) = g.sign := by
    funext i;cases g.sign i <;> rfl
  simp only [dual,YoungDiagram.transpose_transpose,e]

theorem flip_valid {s : Orientation} {A B : YoungDiagram} :
    Valid (dualSign s) A.transpose B.transpose ↔ Valid s A B := by
  cases s with
  | horizontal =>
    exact ⟨fun v => by simpa using TransposeBranch.horizontal v,TransposeBranch.vertical⟩
  | vertical =>
    exact ⟨fun v => by simpa using TransposeBranch.vertical v,TransposeBranch.horizontal⟩

theorem flip_link (T : BitTable cs) (e : Edge) (A B : YoungDiagram) :
    (dual g).Link T e A.transpose B.transpose ↔ g.Link T e A B := by
  cases e <;> simp only [Link,dual,flip_valid,card_transpose]

def flipCut (g : Geometry) (a : Frontier) (cs : List RectangleSchedule.Cell) :
    g.Cut a cs ≃ (dual g).Cut a cs where
  toFun x := {
    bits := x.bits
    shape := transpose x.shape
    start := congrArg YoungDiagram.transpose x.start
    finish i hi := congrArg YoungDiagram.transpose (x.finish i hi)
    link i e he := (flip_link _ _ _ _).mpr (x.link i e he) }
  invFun y := {
    bits := y.bits
    shape := transpose y.shape
    start := by rw [transpose,y.start,dual];simp
    finish i hi := by rw [transpose,y.finish i hi,dual];simp
    link i e he := by
      apply (flip_link _ _ _ _).mp
      simpa only [transpose,YoungDiagram.transpose_transpose] using y.link i e he }
  left_inv x := Geometry.Cut.ext rfl (funext fun i => YoungDiagram.transpose_transpose _)
  right_inv y := Geometry.Cut.ext rfl (funext fun i => YoungDiagram.transpose_transpose _)

theorem exchanged (e : Exchanged g h Z q) : Exchanged (dual g) (dual h) Z q :=
  ⟨by simpa [dual] using e.old,by simpa [dual] using e.initial,e.rows,e.cols⟩

theorem opposite (v : g.Opposite r q) : (dual g).Opposite r q := by
  intro i hi j hj
  exact congrArg dualSign (v i hi j hj)

theorem root_exists {D : YoungDiagram} (T : Fill D) :
    ∃ P : Fill D.transpose, point (tableaux _ P) = singleRoot T := by
  have aux {m : ℕ} (A : Shape m) (h : A.val = D) :
      ∃ U : Tableau A, point U = singleRoot T := by
    obtain ⟨A,hm⟩ := A
    change A = D at h
    subst A m
    exact ⟨T,rfl⟩
  let A : Shape D.transpose.card := ⟨D.transpose,rfl⟩
  obtain ⟨U,e⟩ := aux (shape A) (YoungDiagram.transpose_transpose _)
  exact ⟨(tableaux A).symm U,by rw [Equiv.apply_symm_apply,e]⟩

variable (x : g.Seam r q q)

def flipSeam : (dual g).Seam r q q := flipCut g _ _ x

theorem coverage (T : Fill g.right)
    (pos : ∀ i < r, g.sign (row i) = .vertical)
    (neg : ∀ j < q, g.sign (col j) = .horizontal) :
    (∀ i < r, (dual g).sign (row i) = .horizontal) ∧
    (∀ j < q, (dual g).sign (col j) = .vertical) ∧
    ∃ P : Fill (dual g).right, ∀ {n : ℕ} {B : Shape n} (U : Tableau B),
      (dual (dual g)).chainAmp (transpose (flipSeam x).imageSeries.D) r
        (point (tableaux _ P)) U = g.chainAmp x.imageSeries.D r (singleRoot T) U := by
  refine ⟨fun i hi => congrArg dualSign (pos i hi),fun j hj => congrArg dualSign (neg j hj),?_⟩
  obtain ⟨P,hP⟩ := root_exists T
  refine ⟨P,fun {_} {_} U => ?_⟩
  have e : transpose (flipSeam x).imageSeries.D = x.imageSeries.D :=
    funext fun i => YoungDiagram.transpose_transpose _
  erw [e,hP,twice]

end Fourier.Young.Cut.Panel.Gauge
