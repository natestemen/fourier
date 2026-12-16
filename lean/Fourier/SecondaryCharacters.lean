import Fourier.SecondaryCrossing

/-!
# Characters on physical run intervals

Pull the within-line action out of a reading seed and embed it
at the sum of the band and line offsets. The signed condition
transports through arbitrary prefixes of a stable run exchange.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary
open Young Young.Cut.Panel Contents Carrier.Circuit Strip

variable {N n a : ℕ} {X : Type} {D : Action N X} {z : X → ℂ}

def SignedAt (D : Action N X) (a n : ℕ) (σ : Orientation) (z : X → ℂ) : Prop :=
  ∃ fit : a+n ≤ N, ∀ g : GroupN n, D (Benes.put a fit g) z = (σ.character g : ℂ) • z

theorem Seeds.Seeded.line {μ : Shape n} {b : Bool} {fit : a+n ≤ N}
    (prep : Seeds.Seeded (fun g => D (Benes.put a fit g)) μ b z) (l : ℕ) :
    SignedAt D (a + Reading.offset (Seeds.orient b) μ.val l)
      (Reading.length (Seeds.orient b) μ.val l) (Seeds.orient b) z := by
  have sub := Reading.fits (Seeds.orient b) μ l
  refine ⟨by omega,fun g => ?_⟩
  rw [← Benes.put_put fit sub]
  exact prep.character l g

variable {w : Slot → ℕ} {xs ys : List Slot} {x : Slot} {ms : List Move}

theorem start_eq (h : Loc w x 0 a xs n) (nd : xs.Nodup) :
    start w x a xs = n :=
  (start_loc h.mem _ _ 0).unique h nd

theorem Trace.signedAt (t : Trace xs ms ys) (nd : xs.Nodup) (fit : a + width w xs ≤ N)
    (law : Law D) (hx : x ∈ xs) {σ : Orientation}
    (h : SignedAt D (start w x a xs) (w x) σ z) :
    SignedAt D (start w x a ys) (w x) σ (D (run N w a ms).perm z) := by
  have fit' : a + width w ys ≤ N := by rwa [← width_perm _ t.perm]
  have hy := t.perm.mem_iff.mp hx
  obtain ⟨_,h⟩ := h
  refine ⟨start_fit hy fit',fun g => ?_⟩
  have eq := t.embed_natural (t.perm.nodup_iff.mp nd) fit x g
  rw [embed_mem hx fit,embed_mem hy fit'] at eq
  rw [law.mul,eq,← law.mul,h,map_smul]

namespace Crossing
variable {v j : ℕ} {P : Plan N} (A : Shapes P v j) (c : Crossing)

def entry (v : ℕ) := c.runs v false ++ c.runs v true
def current (r : List Slot) := c.move.pre ++ c.move.x :: c.move.y :: r
def base := P.a + width (volume A) c.move.pre
def origin (d : Bool) := c.base A + if d then volume A c.move.x else 0

theorem entry_unique (v : ℕ) : (c.entry v).Nodup := by
  rw [entry,List.nodup_append]
  exact ⟨row_nodup _ _ List.nodup_range,row_nodup _ _ List.nodup_range,by
    intro i hi k hk e
    subst k
    have contra := (row_slots hi).1.symm.trans (row_slots hk).1
    contradiction⟩

theorem entry_fit {r : List Slot} (fit : P.a + width (volume A) (c.current r) ≤ N) :
    c.base A + width (c.length A) (c.entry v) ≤ N := by
  rw [entry,width_append,run_width,run_width]
  exact step_fit fit

theorem band_origin {r : List Slot} (nd : (c.current r).Nodup) (d : Bool) :
    start (volume A) (c.owner d) P.a (c.current r) = c.origin A d := by
  apply start_eq _ nd
  rw [current,loc_append]
  right
  cases d
  · rw [Loc];left;exact ⟨rfl,rfl⟩
  · rw [Loc];right;rw [Loc];left;exact ⟨rfl,rfl⟩

theorem run_origin {d : Bool} {u : Slot} (hu : u ∈ c.runs v d) :
    start (c.length A) u (c.base A) (c.entry v) =
      c.origin A d + width (c.length A) (row d 0 (List.range u.band)) := by
  obtain ⟨l,hl,rfl⟩ := List.mem_map.mp hu
  apply start_eq _ (c.entry_unique v)
  have loc := Chunks.row_loc (c.length A) (c.origin A d) ((d,0) : Chunks.Key 1)
    (List.mem_range.mp hl)
  rw [entry,loc_append]
  cases d
  · exact .inl loc
  · right;rw [run_width];exact loc

end Crossing
end Fourier.Secondary
