import Fourier.StaircaseExchangeSelect
import Fourier.StaircaseExchangeKernel

/-!
# Mixed reference fillings in the actual saved bank

The direction of a dyadic band is read directly from its block
profile, including the fixed signs of the extreme keys. Restricting
the saved block to this interval gives its current reading character.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange
open Contents Young Carrier.Circuit Secondary Strip
open Young.Cut.Panel (Plan)
open Bands.Bank (Directions saveAll)

variable {N n a c t v j : ℕ} {P : Plan N} {X : Type} {D : Action N X}

def name (i : Chunks.Key j) : Name := (i.1,i.2.val)

theorem name_inj : Function.Injective (name (j := j)) := by
  intro i k e
  have h := congrArg Prod.fst e
  have k := congrArg Prod.snd e
  exact Prod.ext h (Fin.ext k)

def dirs (f : Rule) (p : Profile) : Directions (Chunks.Key j) :=
  fun i l => Seeds.orient (f l (p (name i)))

def bank (D : Action N X) (f : Rule) (p : Profile) (u : X → ℂ) (m : Chunks.File P v j) :=
  saveAll v (Chunks.family P v D false) (dirs f p) (Chunks.keys j) u m

theorem bank_missing (law : Law D) (f : Rule) (p : Profile) (u : X → ℂ)
    (m : Chunks.File P v j) (off : ¬ Chunks.Full m) : bank D f p u m = 0 := by
  unfold Chunks.Full at off
  push Not at off
  obtain ⟨i,hi⟩ := off
  obtain ⟨y,hy⟩ := selected_save (Chunks.laws P v law false) (Chunks.independent P v law)
    (Chunks.unique j) (Chunks.member i) (dirs f p) v u m
  have none : m i = none := by
    cases eq : m i with
    | none => rfl
    | some r => exact (hi r eq).elim
  rw [bank,hy _ (fun _ _ => rfl),none,saved_none _ _ _ (Chunks.laws P v law false _)]

theorem bank_seed (law : Law D) (f : Rule) (p : Profile) (u : X → ℂ)
    (m : Chunks.File P v j) (full : Chunks.Full m) (i : Chunks.Key j) :
    let A := Chunks.savedShapes m full i.1 i.2
    ∃ J : Tableau A → X → ℂ, Intertwines (Chunks.family P v D false i) J ∧
      bank D f p u m = J (Bands.seeds v (dirs f p i) A) := by
  obtain ⟨y,hy⟩ := selected_save (Chunks.laws P v law false) (Chunks.independent P v law)
    (Chunks.unique j) (Chunks.member i) (dirs f p) v u m
  rw [bank,hy _ (fun _ _ => rfl),(full i).choose_spec]
  exact rewrite_seed (Chunks.laws P v law false i) _ _ y

theorem seed_restrict (ha : a+n ≤ N) (hc : c+t ≤ N)
    (A : Shape n) (d : ℕ → Strip.Orientation) {l : ℕ} (lt : l < ranks v)
    (pos : c = a + Reading.offset .horizontal A.val (Reading.first l))
    (sz : t = (Reading.block A l).card)
    {J : Tableau A → X → ℂ}
    (prep : Intertwines (fun g => D (Benes.put a ha g)) J) {b : Bool}
    (sgn : d l = Seeds.orient b) :
    ∃ μ : Shape t, μ.val = Reading.block A l ∧
      Seeds.Seeded (fun g => D (Benes.put c hc g)) μ b (J (Bands.seeds v d A)) := by
  subst t
  subst c
  have ref (i : Fin (Reading.block A l).card) :
      (Bands.seeds v d A).box (Reading.place A l i) =
        Band.translate (Reading.first l) 0
          ((Reading.seed (Seeds.orient b) (Reading.diagram A l)).box i) := by
    rw [← sgn]
    exact Reading.chunk_box A d l lt i
  let T := Bands.seeds v d A
  let cover := Band.covers_of_reference T (Reading.first l) 0 _ ref
  let C : Band (Reading.diagram A l) A := Band.ofTranslate T (Reading.first l) 0
    (offset := Reading.offset .horizontal A.val (Reading.first l))
    (slot := Reading.place A l) (fun _ => rfl) cover
  refine ⟨Reading.diagram A l,rfl,J ∘ C.fill,?_,?_⟩
  · have e : (fun g => D (Benes.put _ hc g)) =
        Bands.intervalAction A (fun g => D (Benes.put a ha g)) l := by
      funext g
      have fit : Reading.offset .horizontal A.val (Reading.first l) + (Reading.block A l).card ≤ n := by
        rw [Reading.block_size]
        exact (Reading.offset_le _ _ _).trans_eq A.property
      rw [← Benes.put_put ha fit];rfl
    rw [e,Bands.same_action A _ l C rfl]
    exact restrict_band C prep
  · exact congrArg J (Band.ofTranslate_reference _ _ _ _ _ _ ref).symm

def origin (v j : ℕ) := initial false (ranks v) j
def destination (v j : ℕ) := initial true (ranks v) j

variable {m : Chunks.File P v j} (full : Chunks.Full m)

theorem total (A : Shapes P v j) (cap : P.x + P.y ≤ v*j) :
    width (volume A) (origin v j) = P.x + P.y := by
  have cov : Covers P (ranks v) j (volume A) := covers A Nat.lt_log2_self (by omega) (by omega)
  rw [origin,initial,width_append,cov.first]
  exact congrArg (P.x + ·) cov.second

theorem at_seed (law : Law D) (cap : P.x+P.y ≤ v*j)
    (f : Rule) (p : Profile) (u : X → ℂ) (x : Slot) (mem : x ∈ origin v j) :
    Chunks.AtSeed D (Chunks.savedShapes m full) (origin v j) x (direction f p x) (bank D f p u m) := by
  obtain ⟨i,l,lt,rfl⟩ := Chunks.tag_of_mem mem
  let A := Chunks.savedShapes m full
  have cov : Covers P (ranks v) j (volume A) := covers A Nat.lt_log2_self (by omega) (by omega)
  obtain ⟨J,prep,eq⟩ := bank_seed law f p u m full i
  have size : volume A (Chunks.tag i l) = (Reading.block (A i.1 i.2) l).card := by
    simp only [volume,Chunks.tag,dif_pos i.2.isLt]
  refine ⟨i,l,?_⟩
  rw [eq]
  unfold carriers
  rw [embed_mem mem (Chunks.width_fit A cov)]
  obtain ⟨μ,h,g⟩ := seed_restrict (D := D) (Chunks.fit P v false i) _
    (A i.1 i.2) (dirs f p i) lt (Chunks.tag_start A Nat.lt_log2_self cov i lt)
    size prep (b := direction f p (Chunks.tag i l)) rfl
  exact ⟨μ,rfl,h,g⟩

theorem moved_seed (law : Law D) (cap : P.x+P.y ≤ v*j)
    (f : Rule) (p : Profile) (u : X → ℂ) {xs : List Slot} {ps : List Move}
    (tr : Trace (origin v j) ps xs) (x : Slot) (mem : x ∈ xs) :
    let A := Chunks.savedShapes m full
    Chunks.AtSeed D A xs x (direction f p x)
      (D (run N (volume A) P.a ps).perm (bank D f p u m)) := by
  obtain ⟨i,l,μ,e,h,g⟩ := at_seed full law cap f p u x (tr.perm.mem_iff.mpr mem)
  have fit : P.a + width (volume (Chunks.savedShapes m full)) (origin v j) ≤ N :=
    by rw [total _ cap]; exact Benes.width_fit P
  exact ⟨i,l,μ,e,h,g.map (tr.across (tr.perm.nodup_iff.mp (unique _ _ _)) fit law x)⟩

end Fourier.Staircase.Exchange
