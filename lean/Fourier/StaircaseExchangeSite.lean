import Fourier.StaircaseExchangeSeed

/-!
# The actual position of each ranked pivot

Only the current list and the saved diagrams enter the address
calculation. The proof uses the permutation of the completed jobs
to identify the physical subinterval as the transported copy.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Contents Young Secondary Carrier.Circuit
open Young.Cut.Panel (Plan)

variable {N v j : ℕ} {P : Plan N} {X : Type} {D : Action N X}
    {xs : List Slot} {ps : List Move} {m : Chunks.File P v j}

def atPosition (D : Action N X) (a n : ℕ) : Action n X :=
  fun g => if fit : a + n ≤ N then D (Benes.put a fit g) else D 1

def site (D : Action N X) (A : Shapes P v j) (xs : List Slot) (i : Chunks.Key j) :
    Bands.CutActions (Chunks.amount P v i) X :=
  fun μ l => atPosition D (Secondary.start (volume A) (Chunks.tag i l) P.a xs) (Bands.area μ l)

theorem initial_action (D : Action N X) (P : Plan N) (v : ℕ) (i : Chunks.Key j)
    (μ : Shape (Chunks.amount P v i)) (l : ℕ) :
    Bands.intervalAction μ (Chunks.family P v D false i) l =
      atPosition D (Chunks.offset P v false i + Reading.offset .horizontal μ.val (Reading.first l))
        (Bands.area μ l) := by
  have sub : Reading.offset .horizontal μ.val (Reading.first l) + Bands.area μ l ≤
      Chunks.amount P v i := by
    rw [Bands.area,Reading.block_size]
    exact (Reading.offset_le _ _ _).trans_eq μ.property
  have fit := Chunks.fit P v false i
  funext g
  rw [atPosition,dif_pos (by omega),← Benes.put_put fit sub]
  rfl

theorem transported (law : Law D) {w : Slot → ℕ} {ids : List Slot} (tr : Trace ids ps xs)
    (nd : xs.Nodup) (fit : P.a + width w ids ≤ N) {x : Slot} (mem : x ∈ ids)
    {n : ℕ} (size : n = w x) :
    Across (atPosition D (Secondary.start w x P.a ids) n)
      (atPosition D (Secondary.start w x P.a xs) n) (D (run N w P.a ps).perm).toLinearMap := by
  subst n
  have fit' : P.a + width w xs ≤ N := by rwa [← width_perm w tr.perm]
  have mem' := tr.perm.mem_iff.mp mem
  have h := tr.across nd fit law x
  unfold carriers at h
  rw [embed_mem mem fit,embed_mem mem' fit'] at h
  intro g z
  rw [atPosition,atPosition,dif_pos (start_fit mem fit),dif_pos (start_fit mem' fit')]
  exact h g z

theorem selected (full : Chunks.Full m) (law : Law D)
    (cap : P.x+P.y ≤ v*j) (tr : Trace (origin v j) ps xs) (i : Chunks.Key j) :
    let A := Chunks.savedShapes m full
    Bands.Selected v (Chunks.family P v D false i) (site D A xs i)
      (D (run N (volume A) P.a ps).perm).toLinearMap (m i) := by
  intro A r hr l lt
  have eq := Option.some.inj (hr.symm.trans (full i).choose_spec)
  subst r
  have cov : Covers P (ranks v) j (volume A) := covers A Nat.lt_log2_self (by omega) (by omega)
  have loc := Chunks.tag_loc A Nat.lt_log2_self cov i lt
  change Across (Bands.intervalAction (A i.1 i.2) _ l)
    (atPosition D (Secondary.start (volume A) (Chunks.tag i l) P.a xs) _) _
  erw [initial_action D P v i (A i.1 i.2) l,← Chunks.tag_start A Nat.lt_log2_self cov i lt]
  exact transported law tr (tr.perm.nodup_iff.mp (unique _ _ _))
    (Chunks.width_fit A cov) loc.mem (by simp [volume,Chunks.tag,i.2.isLt,Bands.area])

def pivotAt (D : Action N X) (f : Rule) (p : Profile) (m : Chunks.File P v j)
    (full : Chunks.Full m) (xs : List Slot) (k : Name) (y : X → ℂ) :=
  if h : k.2 < j then
    let i : Chunks.Key j := (k.1,⟨k.2,h⟩)
    Bands.pivot (dirs f p i) (dirs f (toggle p k) i) v
      (site D (Chunks.savedShapes m full) xs i) (fun _ => y) (m i)
  else y

theorem pivot_at (full : Chunks.Full m) (law : Law D) (cap : P.x+P.y ≤ v*j)
    (tr : Trace (origin v j) ps xs) (f : Rule) (p : Profile) (k : Name) (u : X → ℂ) :
    let A := Chunks.savedShapes m full
    let L := D (run N (volume A) P.a ps).perm
    pivotAt D f p m full xs k (L (bank D f p u m)) = L (bank D f (toggle p k) u m) := by
  dsimp only [pivotAt]
  split
  next h =>
    let i : Chunks.Key j := (k.1,⟨k.2,h⟩)
    have same (a : Chunks.Key j) (ne : a ≠ i) : dirs f (toggle p k) a = dirs f p a := by
      have off : name a ≠ k := fun e => ne (name_inj (show name a = name i from e))
      funext l; rw [dirs,dirs,toggle_off p off]
    exact selected_turn (Chunks.laws P v law false) (Chunks.independent P v law)
      (Chunks.unique j) (Chunks.member i) (min_le_left _ _) same u m (selected full law cap tr i)
  next h =>
    have eq : dirs (j := j) f (toggle p k) = dirs f p := by
      funext i l
      have off : name i ≠ k := fun e => h ((congrArg Prod.snd e) ▸ i.2.isLt)
      rw [dirs,dirs,toggle_off p off]
    rw [bank,bank,eq]

end Fourier.Staircase.Exchange
