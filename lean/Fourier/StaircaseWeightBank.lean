import Fourier.StaircaseWeightRestore
import Fourier.ReadingPrepared

/-!
# Ranked changes and direct restoration of the whole bank

The two cuts and their band actions can depend on the complete file of saved
indices.  At an intermediate cut only the band of the selected shape must
intertwine.  No action of an entire unsorted block is required there.
-/

noncomputable section
open scoped Classical

namespace Fourier.Staircase.Bands.Bank
open Contents Contents.Reading Strip Carrier Carrier.Circuit Contents.Reading.Bank

variable {I X Y Z : Type} {k : I → ℕ} {w : ℕ}

abbrev Directions (I : Type) := I → ℕ → Orientation
abbrev CutFamily (k : I → ℕ) (Y : Type) := ∀ i, CutActions (k i) Y

/-- The first save happens at the tail of the list. -/
def saveAll (w : ℕ) (D : Family k X) (d : Directions I) :
    List I → (X → ℂ) → MemoryFile k → X → ℂ
  | [], v => put (Contents.Reading.Bank.blank k) v
  | i::is, v => fun m => saved (D i) (seeds w (d i))
      (saveAll w D d is v (Function.update m i none)) (m i)

/-- The output swaps the original indices back in reverse order. -/
def restoreAll (w : ℕ) (F : Family k Z) (e : Directions I) :
    List I → (MemoryFile k → Z → ℂ) → MemoryFile k → Z → ℂ
  | [], z => z
  | i::is, z => restoreAll w F e is (fun m =>
      Carrier.Circuit.shift (F i) (save (seeds w (e i)))
        (fun a => z (Function.update m i a)) (m i))

/-- A fixed branch executes each chunk's ranked batch in order. -/
def pivotAll (w : ℕ) (E : CutFamily k Y) (d e : Directions I) :
    List I → MemoryFile k → (Y → ℂ) → Y → ℂ
  | [], _, v => v
  | i::is, m, v => pivotAll w E d e is (Function.update m i none)
      (pivot (d i) (e i) w (E i) (fun _ => v) (m i))

variable (d e : Directions I) {D : Family k X} {F : Family k Z} {E : CutFamily k Y}
    {L : (X → ℂ) →ₗ[ℂ] Y → ℂ} {H : (X → ℂ) →ₗ[ℂ] Z → ℂ}

def select (w : ℕ) (D : Family k X) (e : Directions I)
    (i : I) (m : MemoryFile k) :=
  (forget (m i)).comp (saved (D i) (seeds w (e i)))

theorem select_across (law : ∀ i, Law (D i)) (ind : Independent D)
    {i j : I} (ne : j ≠ i) (m : MemoryFile k) :
    Across (D j) (D j) (select w D e i m) := by
  intro g v
  exact (saved_across (law i) (L := (D j g).toLinearMap) (ind j i ne g)
    (seeds w (e i)) v (m i)).symm

/-- The intermediate list of actions is on *bands*, even if they are no
longer adjacent to any other band of the same chunk. -/
theorem pivot_all (fit : ∀ i, k i ≤ w) (law : ∀ i, Law (D i))
    (ind : Independent D) (is : List I) (nd : is.Nodup) (m : MemoryFile k)
    (cuts : ∀ i ∈ is, Selected w (D i) (E i) L (m i)) (v : X → ℂ) :
    pivotAll w E d e is m (L (saveAll w D d is v m)) = L (saveAll w D e is v m) := by
  induction is generalizing m L with
  | nil => rfl
  | cons i is ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    simp only [saveAll, pivotAll]
    rw [pivot_at (d i) (e i) (fit i) (law i) _ _
      (cuts i List.mem_cons_self)]
    apply ih (L := L.comp (select w D e i m)) nd
    intro j hj
    have ne : j ≠ i := fun h => fresh (h ▸ hj)
    rw [Function.update_of_ne ne]
    intro r h j' hj'
    apply (cuts j (List.mem_cons_of_mem _ hj) r h j' hj').comp
    exact (select_across e law ind ne m).restrict
      (band .horizontal (first j') (width j') r.1).embed

private theorem untouched_bank (w : ℕ) (is : List I) (v : X → ℂ) {i : I}
    (fresh : i ∉ is) (m : MemoryFile k) (h : m i ≠ none) :
    saveAll w D e is v m = 0 := by
  induction is generalizing m with
  | nil => exact if_neg (show m ≠ Contents.Reading.Bank.blank k from fun eq => h (congrFun eq i))
  | cons j js rest =>
    obtain ⟨ne,absent⟩ := not_or.mp (mt List.mem_cons.mpr fresh)
    simp only [saveAll]
    rw [rest absent (Function.update m j none) (by rwa [Function.update_of_ne ne]),map_zero]
    rfl

/-- Undoing all the saves uses the whole-block action only on input and
output. The saved files have support on the blank value at the end. -/
theorem direct_clear (w : ℕ) (law : ∀ i, Law (D i))
    (across : ∀ i, Across (D i) (F i) H) (is : List I) (nd : is.Nodup) (v : X → ℂ) :
    restoreAll w F e is (parallel (MemoryFile k) H (saveAll w D e is v)) =
      put (Contents.Reading.Bank.blank k) (H v) := by
  induction is with
  | nil => exact parallel_put H (Contents.Reading.Bank.blank k) v
  | cons i is ih =>
    obtain ⟨fresh,nd⟩ := List.nodup_cons.mp nd
    rw [restoreAll]
    apply Eq.trans _ (ih nd)
    apply congrArg (restoreAll w F e is)
    funext m
    have eq : (fun a => parallel (MemoryFile k) H (saveAll w D e (i::is) v)
        (Function.update m i a)) =
        parallel (Memory (k i)) H (saved (D i) (seeds w (e i))
          (saveAll w D e is v (Function.update m i none))) := by
      funext a
      simp only [parallel,LinearMap.coe_mk,AddHom.coe_mk,saveAll,Function.update_self,
        Function.update_idem]
    rw [eq]
    have clean := congrFun ((across i).save_restore (law i) (seeds w (e i))
      (saveAll w D e is v (Function.update m i none))) (m i)
    apply clean.trans
    change _ = H (saveAll w D e is v m)
    by_cases h : m i = none
    · have hm : Function.update m i none = m := by rw [← h,Function.update_eq_self]
      rw [put,if_pos h,hm]
    · rw [put,if_neg h,untouched_bank e w is v fresh m h,map_zero]

/-- Each saved file m may select its own sorting permutations and cut, so
long as the two pieces with output unsorts compose to the same ideal map. -/
theorem bank_identity (fit : ∀ i, k i ≤ w) (law : ∀ i, Law (D i))
    (ind : Independent D) (is : List I) (nd : is.Nodup)
    (L : MemoryFile k → (X → ℂ) →ₗ[ℂ] Y → ℂ)
    (K : MemoryFile k → (Y → ℂ) →ₗ[ℂ] Z → ℂ)
    (E : MemoryFile k → CutFamily k Y)
    (cuts : ∀ m i, i ∈ is → Selected w (D i) (E m i) (L m) (m i))
    (endpoints : ∀ m, (K m).comp (L m) = H)
    (across : ∀ i, Across (D i) (F i) H) (v : X → ℂ) :
    restoreAll w F e is (fun m =>
      K m (pivotAll w (E m) d e is m (L m (saveAll w D d is v m)))) =
      put (Contents.Reading.Bank.blank k) (H v) := by
  apply Eq.trans _ (direct_clear e w law across is nd v)
  apply congrArg (restoreAll w F e is)
  funext m
  rw [pivot_all d e fit law ind is nd m (cuts m) v]
  exact DFunLike.congr_fun (endpoints m) _

end Fourier.Staircase.Bands.Bank
