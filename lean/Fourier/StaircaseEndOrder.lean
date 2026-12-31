import Fourier.StaircaseProfileLocalMenus

/-!
# The physical order of a strip read

The cut holds one-based coordinate pairs in lexicographic order and
pads the tail with zeros. On a vertical strip the original column is
weakly decreasing, so reversing the public addresses gives increasing
keys after transposition. Within a key the values then decrease.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Profile.EdgeScan
open RectangleSchedule Sweep Strip Young Young.StripSeed YoungDiagram Finset LocalRows DiagramWindow

variable {k : ℕ} {F : Finset Cell} {s : Orientation} {A B : YoungDiagram}

/-- Public address permutation. The reversal also reverses the padding. -/
def source (s : Orientation) (i : Fin k) : Fin k :=
  if s = .vertical then i.rev else i

theorem involutive (s : Orientation) (i : Fin k) : source s (source s i) = i := by
  cases s <;> simp [source]

def data (s : Orientation) (F : Finset Cell) (i : Fin k) :=
  rotate s (Store.position F (source s i).val)

def active (V : Fin k → Cell) (i : Fin k) := 0 < (V i).1

def point (V : Fin k → Cell) (i : Fin k) := ((V i).1-1,(V i).2-1)

theorem live (s : Orientation) (F : Finset Cell) (i : Fin k) :
    active (data s F) i ↔ (source s i).val < F.card := by
  unfold active data Store.position
  split
  · next e => cases s <;> simp [rotate, *]
  · next e => cases s <;> simp [rotate, *]

theorem entry {i : Fin k} (h : active (data s F) i) :
    point (data s F) i = rotate s (Store.sorted F ⟨_,(live _ _ _).mp h⟩).val := by
  have e := (live _ _ _).mp h
  rw [point,data,Store.position,dif_pos e]
  cases s <;> simp [rotate,Prod.swap]

theorem positive {i : Fin k} (h : active (data s F) i) : 0 < (data s F i).2 := by
  rw [data,Store.position,dif_pos ((live _ _ _).mp h)]
  cases s <;> simp [rotate,Prod.swap]

theorem contains {i : Fin k} (h : active (data s F) i) :
    point (data s F) i ∈ changed s F := by
  rw [entry h]
  exact mem_image_of_mem _ (Store.sorted _ _).property

theorem covers (cap : F.card ≤ k) {x : Cell} (h : x ∈ changed s F) :
    ∃ i : Fin k, active (data s F) i ∧ point (data s F) i = x := by
  obtain ⟨y,mem,rfl⟩ := mem_image.mp h
  obtain ⟨i,eq⟩ := (Store.sorted F).surjective ⟨y,mem⟩
  let j := source s (i.castLE cap)
  have hj : active (data s F) j := by
    rw [live,show source s j = _ from involutive _ _]; exact i.isLt
  refine ⟨j,hj,?_⟩
  rw [entry hj]
  have e : (⟨(source s j).val,(live _ _ _).mp hj⟩ : Fin F.card) = i :=
    by apply Fin.ext; simp [j,involutive]
  rw [e,eq]

theorem between {i j l : Fin k} (u : active (data s F) i)
    (v : active (data s F) l) (a : i ≤ j) (z : j ≤ l) : active (data s F) j := by
  rw [live] at *
  cases s <;> simp only [source,if_true,if_false,reduceCtorEq,Fin.val_rev] at * <;> omega

theorem ordered {i j : Fin F.card} (h : i < j) :
    let x := (Store.sorted F i).val
    let y := (Store.sorted F j).val
    x.1 < y.1 ∨ (x.1 = y.1 ∧ x.2 < y.2) := by
  have e := ((F.image toLex).orderIsoOfFin (card_image_of_injective _ toLex.injective)).strictMono h
  exact Prod.Lex.lt_iff.mp e

theorem column {x : Cell} (v : Vertical A B) (h : x ∈ B.cells \ A.cells) :
    x.2 = A.rowLen x.1 := by
  have lo : A.rowLen x.1 ≤ x.2 :=
    le_of_not_gt fun e => (mem_sdiff.mp h).2 (mem_iff_lt_rowLen.mpr e)
  have hi := (mem_iff_lt_rowLen.mp (mem_sdiff.mp h).1).trans_le (vertical_iff.mp v x.1).2
  omega

/-- Within an active block the keys increase, and ties are broken by
the appropriate order on the second coordinates. -/
theorem order (v : Valid s A B) {i j : Fin k} (lt : i < j)
    (hi : active (data s (B.cells \ A.cells)) i)
    (hj : active (data s (B.cells \ A.cells)) j) :
    let x := point (data s (B.cells \ A.cells)) i
    let y := point (data s (B.cells \ A.cells)) j
    x.1 < y.1 ∨ (x.1 = y.1 ∧ if s = .vertical then y.2 < x.2 else x.2 < y.2) := by
  let F := B.cells \ A.cells
  let a : Fin F.card := ⟨_,(live _ _ _).mp hi⟩
  let b : Fin F.card := ⟨_,(live _ _ _).mp hj⟩
  rw [entry hi,entry hj]
  change let x := rotate s (Store.sorted F a).val
         let y := rotate s (Store.sorted F b).val
         x.1 < y.1 ∨ (x.1 = y.1 ∧ if s = .vertical then y.2 < x.2 else x.2 < y.2)
  cases s with
  | horizontal =>
    have h := ordered (show a < b by simp [a,b,source,Fin.lt_def,lt])
    simpa only [rotate,reduceCtorEq,if_false] using h
  | vertical =>
    have h := ordered (show b < a by simp [a,b,source,Fin.lt_def,Fin.val_rev]; omega)
    let x := (Store.sorted F a).val
    let y := (Store.sorted F b).val
    have f : x.2 = A.rowLen x.1 := column v (Store.sorted F a).property
    have g : y.2 = A.rowLen y.1 := column v (Store.sorted F b).property
    have e : y.1 < x.1 := h.resolve_right (fun bad =>
      (ne_of_lt bad.2) (g.trans ((congrArg _ bad.1).trans f.symm)))
    have bound : x.2 ≤ y.2 := f.trans_le ((A.rowLen_anti _ _ e.le).trans_eq g.symm)
    simp only [rotate,if_true,Prod.fst_swap,Prod.snd_swap]
    change x.2 < y.2 ∨ (x.2 = y.2 ∧ y.1 < x.1)
    exact bound.lt_or_eq.imp_right fun eq => ⟨eq,e⟩

end Fourier.Staircase.Profile.EdgeScan
