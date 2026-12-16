import Fourier.PieriCoefficients
import Fourier.DiagramWindow

/-!
# Canonical signed strip fillings

The decreasing signed-content word is a linear extension of a skew
strip. Extend any tableau of the lower shape by that word. Adding the
new corner last gives a single ambient tableau for the two overlapping
Pieri intervals. All statements allow an empty common strip.
-/

noncomputable section
open scoped Classical Matrix
namespace Fourier.Young.StripSeed
open Contents Strip Equiv Triangular DiagramWindow PieriDetour YoungDiagram

variable {A B C F : YoungDiagram} {s : Orientation} {x y : Cell} {m n h : ℕ}

def Valid : Orientation → YoungDiagram → YoungDiagram → Prop
  | .vertical => Vertical
  | .horizontal => Horizontal

theorem Valid.le (v : Valid s A B) : A ≤ B := by cases s <;> exact v.1

theorem Valid.sub (v : Valid s A B) (l : A ≤ C) (r : F ≤ B) (e : C ≤ F) :
    Valid s C F := by
  cases s
  · exact ⟨e, fun i j k a b c d => v.2 i j k (r a) (fun t => b (l t)) (r c) (fun t => d (l t))⟩
  · exact ⟨e, fun i j k a b c d => v.2 i j k (r a) (fun t => b (l t)) (r c) (fun t => d (l t))⟩

def code : Orientation → Cell → ℤ
  | .vertical, a => (a.2 : ℤ) - a.1
  | .horizontal, a => (a.1 : ℤ) - a.2

theorem physical (s : Orientation) (a : Cell) : s.physical (code s a : ℝ) = content a := by
  cases s <;> simp [Orientation.physical, code, content]

theorem Valid.anti (v : Valid s A B) (hx : x ∈ B.cells \ A.cells)
    (hy : y ∈ B.cells \ A.cells) (e : x < y) : code s y < code s x := by
  obtain ⟨hx,hx'⟩ := Finset.mem_sdiff.mp hx
  obtain ⟨hy,hy'⟩ := Finset.mem_sdiff.mp hy
  have ⟨p,q⟩ := Prod.le_def.mp e.le
  have ne := e.ne
  cases s with
  | vertical =>
    have h := v.2 x.1 x.2 y.2 hx hx' (B.isLowerSet (Prod.le_def.mpr ⟨p,le_rfl⟩) hy)
      (fun a => hx' (A.isLowerSet (show x ≤ (x.1,y.2) from Prod.le_def.mpr ⟨le_rfl,q⟩) a))
    have : x.1 ≠ y.1 := fun a => ne (Prod.ext a h)
    simp only [code]
    omega
  | horizontal =>
    have h := v.2 x.1 y.1 x.2 hx hx' (B.isLowerSet (show (y.1,x.2) ≤ y from Prod.le_def.mpr ⟨le_rfl,q⟩) hy)
      (fun a => hx' (A.isLowerSet (show x ≤ (y.1,x.2) from Prod.le_def.mpr ⟨p,le_rfl⟩) a))
    have : x.2 ≠ y.2 := fun a => ne (Prod.ext h a)
    simp only [code]
    omega

theorem Valid.inj (v : Valid s A B) : Set.InjOn (code s) ↑(B.cells \ A.cells) := by
  intro x hx y hy e
  have comp : x ≤ y ∨ y ≤ x := by
    cases s <;> simp only [code] at e <;> simp only [Prod.le_def] <;> omega
  rcases comp with g | g
  · exact g.eq_or_lt.resolve_right (fun l => (v.anti hx hy l).ne e.symm)
  · exact (g.eq_or_lt.resolve_right (fun l => (v.anti hy hx l).ne e)).symm

/-- An incoming and an outgoing endpoint cannot occupy the same
diagonal. Otherwise the old strip already contains a forbidden pair. -/
theorem Valid.gap (v : Valid s A B) (hx : x ∈ B.cells \ A.cells)
    (add : Adds B C y) : content y ≠ content x := by
  intro he
  unfold content at he
  have eq : (y.2 : ℤ) - y.1 = (x.2 : ℤ) - x.1 := by exact_mod_cast he
  have ⟨hx,hx'⟩ := Finset.mem_sdiff.mp hx
  have no : ¬ y ≤ x := fun t => add.fresh (B.isLowerSet t hx)
  rw [Prod.le_def] at no
  have p : x.1 < y.1 := by omega
  have q : x.2 < y.2 := by omega
  have lower (z : Cell) (hz : z ≤ y) (ne : z ≠ y) : z ∈ B.cells := by
    have hm : z ∈ C.cells := C.isLowerSet hz add.mem
    rw [add.cells, Finset.mem_insert] at hm
    exact hm.resolve_left ne
  cases s
  · exact q.ne (v.2 x.1 x.2 y.2 hx hx'
      (lower _ (Prod.le_def.mpr ⟨p.le,le_rfl⟩) (fun e => by have t := congrArg Prod.fst e; exact p.ne t))
      (fun t => hx' (A.isLowerSet (show x ≤ (x.1,y.2) from Prod.le_def.mpr ⟨le_rfl,q.le⟩) t)))
  · exact p.ne (v.2 x.1 y.1 x.2 hx hx'
      (lower _ (Prod.le_def.mpr ⟨le_rfl,q.le⟩) (fun e => by have t := congrArg Prod.snd e; exact q.ne t))
      (fun t => hx' (A.isLowerSet (show x ≤ (y.1,x.2) from Prod.le_def.mpr ⟨p.le,le_rfl⟩) t)))

namespace Valid

variable (v : Valid s A B) (len : B.card = A.card + h)

private def encode (v : Valid s A B) :
    ↥(B.cells \ A.cells) ≃ ↥((B.cells \ A.cells).image (code s)) :=
  Equiv.ofBijective
    (fun a => ⟨code s a.val, Finset.mem_image_of_mem _ a.property⟩)
    ⟨fun _ _ e => Subtype.ext (v.inj (Subtype.property _) (Subtype.property _) (congrArg Subtype.val e)),
     fun z => by
      obtain ⟨a,ha,hz⟩ := Finset.mem_image.mp z.property
      exact ⟨⟨a,ha⟩,Subtype.ext hz⟩⟩

include v len in
private theorem size : ((B.cells \ A.cells).image (code s)).card = h := by
  rw [Finset.card_image_iff.mpr v.inj, Finset.card_sdiff_of_subset (cells_subset_iff.mpr v.le)]
  change B.card - A.card = h
  omega

/-- Enumerate the skew cells in increasing signed-content order. -/
def order (v : Valid s A B) (len : B.card = A.card + h) :
    Fin h ≃ ↥(B.cells \ A.cells) :=
  ((Finset.orderIsoOfFin _ (size v len)).toEquiv).trans v.encode.symm

def labels (v : Valid s A B) (len : B.card = A.card + h) (i : Fin h) : ℝ :=
  code s (v.order len i).val

theorem sortedZ : StrictMono (fun i => code s (v.order len i).val) := by
  intro i j e
  change (v.encode (v.order len i)).val < (v.encode (v.order len j)).val
  simp only [order, Equiv.trans_apply, Equiv.apply_symm_apply]
  exact (Finset.orderIsoOfFin _ (size v len)).strictMono e

theorem sorted : StrictMono (v.labels len) := by
  intro i j e
  exact Int.cast_lt.mpr (v.sortedZ len e)

theorem decreasing : StrictAnti (v.labels len ∘ Fin.revPerm) :=
  (v.sorted len).comp_strictAnti Fin.rev_strictAnti

theorem separated : Separated (v.labels len) := separated_of_int _ (v.sortedZ len).injective

theorem prod_labels {M : Type} [CommMonoid M] (f : ℝ → M) :
    (∏ i, f (v.labels len i)) = ∏ d ∈ B.cells \ A.cells, f (code s d) :=
  ((v.order len).prod_comp (fun z => f (code s z.val))).trans
    (Finset.prod_coe_sort _ (fun d => f (code s d)))

theorem mem_labels (hx : x ∈ B.cells \ A.cells) :
    (code s x : ℝ) ∈ Set.range (v.labels len) := by
  obtain ⟨i,hi⟩ := (v.order len).surjective ⟨x,hx⟩
  exact ⟨i, by rw [labels, hi]⟩

end Valid

section Filling

variable {L : Shape m} {ν : Shape n} (v : Valid s L.val ν.val)
    (len : n = m + h) (T : Tableau L)

theorem length_eq (L : Shape m) (ν : Shape n) (len : n = m + h) :
    ν.val.card = L.val.card + h := by rw [ν.property, L.property, len]

private def entry (i : Fin n) : ↥ν.val.cells :=
  if e : i.val < m then ⟨T.box ⟨i.val,e⟩, v.le (T.val ⟨i.val,e⟩).property⟩
  else
    let j : Fin h := ⟨i.val - m, by omega⟩
    let z := v.order (length_eq L ν len) j.rev
    ⟨z.val,(Finset.mem_sdiff.mp z.property).1⟩

private theorem entry_inj : Function.Injective (entry v len T) := by
  intro i j eq
  have he := congrArg Subtype.val eq
  unfold entry at he
  split at he <;> split at he
  · have e := congrArg Fin.val (T.box_injective he)
    exact Fin.ext e
  · exact ((Finset.mem_sdiff.mp (Subtype.property _)).2
      ((T.mem_iff _).mpr ⟨_,he⟩)).elim
  · exact ((Finset.mem_sdiff.mp (Subtype.property _)).2
      ((T.mem_iff _).mpr ⟨_,he.symm⟩)).elim
  · have e := (v.order (length_eq L ν len)).injective (Subtype.ext he)
    have g := congrArg Fin.val (Fin.revPerm.injective e)
    simp only at g
    exact Fin.ext (by omega)

private theorem entry_order (i j : Fin n) (e : (entry v len T i).val < (entry v len T j).val) :
    i < j := by
  unfold entry at e
  split at e <;> split at e
  · exact T.property _ _ e
  · omega
  · rename_i hl hr
    let a : Fin h := ⟨i.val - m, by omega⟩
    have ha := (v.order (length_eq L ν len) a.rev).property
    exact ((Finset.mem_sdiff.mp ha).2 (L.val.isLowerSet e.le (T.val ⟨j.val,hr⟩).property)).elim
  · let a : Fin h := ⟨i.val - m, by omega⟩
    let b : Fin h := ⟨j.val - m, by omega⟩
    have ha := (v.order (length_eq L ν len) a.rev).property
    have hb := (v.order (length_eq L ν len) b.rev).property
    have lt : b.rev < a.rev := (v.sortedZ (length_eq L ν len)).lt_iff_lt.mp (v.anti ha hb e)
    have hab := Fin.lt_def.mp (Fin.rev_lt_rev.mp lt)
    dsimp [a,b] at hab
    omega

/-- Extend a fixed prefix by the unique decreasing signed-content order. -/
def fill : Tableau ν :=
  ⟨Equiv.ofBijective (entry v len T) ((Fintype.bijective_iff_injective_and_card _).mpr
    ⟨entry_inj v len T, by rw [Fintype.card_fin, Fintype.card_coe]; exact ν.property.symm⟩),
    entry_order v len T⟩

theorem fill_before (i : Fin n) (j : Fin m) (pos : i.val = j.val) :
    eigen ν (fill v len T) i = eigen L T j := by
  have e : i.val < m := pos ▸ j.isLt
  change content (entry v len T i).val = content (T.box j)
  rw [entry, dif_pos e]
  exact congrArg (fun k => content (T.box k)) (Fin.ext pos)

theorem fill_after (i : Fin n) (j : Fin h) (pos : i.val = m + j.val) :
    eigen ν (fill v len T) i =
      s.physical (v.labels (length_eq L ν len) (Fin.revPerm j)) := by
  have e : ¬i.val < m := by omega
  change content (entry v len T i).val = _
  rw [entry, dif_neg e, Valid.labels, physical]
  dsimp
  rw [show (⟨i.val - m,by omega⟩ : Fin h) = j from Fin.ext (by dsimp; omega)]

end Filling

private theorem permutation {X Y : Fin h → ℝ} (inj : Function.Injective Y)
    (sub : ∀ i, Y i ∈ Set.range X) : ∃ π : Perm (Fin h), X ∘ π = Y := by
  choose f hf using sub
  have hi : Function.Injective f := by
    intro i j e
    apply inj
    rw [← hf i, ← hf j, e]
  exact ⟨Equiv.ofBijective f (Finite.injective_iff_bijective.mp hi), funext hf⟩

theorem Valid.cons (v : Valid s A B) (w : Valid s C B) (e : Adds A C x)
    (k : B.card = A.card + (h+1)) (l : B.card = C.card + h) :
    ∃ π : Perm (Fin (h+1)), v.labels k ∘ π =
      (Fin.cons (code s x : ℝ) (w.labels l) : Fin (h+1) → ℝ) := by
  have hx : x ∈ B.cells \ A.cells := Finset.mem_sdiff.mpr ⟨w.le e.mem,e.fresh⟩
  have sub (i : Fin h) : (w.order l i).val ∈ B.cells \ A.cells := by
    obtain ⟨p,q⟩ := Finset.mem_sdiff.mp (w.order l i).property
    exact Finset.mem_sdiff.mpr ⟨p,fun h => q (e.le h)⟩
  apply permutation
  · refine Fin.cons_injective_iff.mpr ⟨?_,(w.sorted l).injective⟩
    rintro ⟨i,hi⟩
    have hix := v.inj (sub i) hx (Int.cast_injective (α := ℝ) hi)
    exact (Finset.mem_sdiff.mp (w.order l i).property).2 (hix.symm ▸ e.mem)
  · intro i
    cases i using Fin.cases with
    | zero => rw [Fin.cons_zero]; exact v.mem_labels k hx
    | succ j => rw [Fin.cons_succ]; exact v.mem_labels k (sub j)

theorem Valid.snoc (v : Valid s A C) (w : Valid s A B) (e : Adds B C x)
    (k : C.card = A.card + (h+1)) (l : B.card = A.card + h) :
    ∃ ρ : Perm (Fin (h+1)), v.labels k ∘ ρ =
      (Fin.snoc (w.labels l) (code s x : ℝ) : Fin (h+1) → ℝ) := by
  have hx : x ∈ C.cells \ A.cells :=
    Finset.mem_sdiff.mpr ⟨e.mem,fun t => e.fresh (w.le t)⟩
  have sub (i : Fin h) : (w.order l i).val ∈ C.cells \ A.cells := by
    obtain ⟨p,q⟩ := Finset.mem_sdiff.mp (w.order l i).property
    exact Finset.mem_sdiff.mpr ⟨e.le p,q⟩
  apply permutation
  · refine Fin.snoc_injective_iff.mpr ⟨(w.sorted l).injective,?_⟩
    rintro ⟨i,hi⟩
    have hix := v.inj (sub i) hx (Int.cast_injective (α := ℝ) hi)
    exact e.fresh (hix ▸ (Finset.mem_sdiff.mp (w.order l i).property).1)
  · intro i
    cases i using Fin.lastCases with
    | last => rw [Fin.snoc_last]; exact v.mem_labels k hx
    | cast j => rw [Fin.snoc_castSucc]; exact v.mem_labels k (sub j)

section Corner
variable {L : Shape m} {ν : Shape n} {μ : Shape (n+1)}
  (v : Valid s L.val ν.val) (len : n = m + h) (T : Tableau L) (add : Adds ν.val μ.val y)

def corner : Tableau μ := addLast add.le (fill v len T)

theorem corner_last :
    eigen μ (corner v len T add) (Fin.last n) = content y :=
  (Grid.edge_eq add.le (fill v len T)).trans (edge_content add)

theorem corner_before (i : Fin n) (j : Fin m) (pos : i.val = j.val) :
    eigen μ (corner v len T add) i.castSucc = eigen L T j := by
  simpa only [corner, eigen, Tableau.content, addLast_box] using fill_before v len T i j pos

theorem corner_word (M : Interval (n+1) h) (hm : ∀ i, (M.slot i).val = m + i.val) :
    let u := eigen μ (corner v len T add)
    u = M.word s u (v.labels (length_eq L ν len)) Fin.revPerm := by
  dsimp only
  funext j
  by_cases hj : j ∈ Set.range M.slot
  · obtain ⟨i,rfl⟩ := hj
    rw [M.inside]
    let a : Fin n := ⟨m+i.val,by omega⟩
    have ha : M.slot i = a.castSucc := Fin.ext (hm i)
    rw [ha]
    simpa only [corner,eigen,Tableau.content,addLast_box] using fill_after v len T a i rfl
  · exact (Function.extend_apply' _ _ j hj).symm

end Corner

end Fourier.Young.StripSeed
