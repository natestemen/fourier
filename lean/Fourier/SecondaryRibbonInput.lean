import Fourier.SecondaryCharacters

/-!
# The two signed operands of every mixed ribbon call

A partial ribbon program transports the required within-run
characters. The formulas below identify the two consecutive
physical intervals at the actual call, including adjoints and
zero-length runs.
-/

noncomputable section
open scoped Classical
namespace Fourier.Secondary.Crossing
open Young Young.Cut.Panel Contents Carrier.Circuit Strip

variable {N j v : ℕ} {P : Plan N} {X : Type} {D : Action N X}
  {z : X → ℂ} (A : Shapes P v j) (c : Crossing)

theorem first_signed {r : List Slot} (nd : (c.current r).Nodup)
    (fit : P.a + width (volume A) (c.current r) ≤ N) {d : Bool} {u : Slot}
    (hu : u ∈ c.runs v d)
    (h : Chunks.AtSeed D A (c.current r) (c.owner d) (c.vertical (c.owner d)) z) :
    SignedAt D (start (c.length A) u (c.base A) (c.entry v)) (c.length A u) (c.sign u.side) z := by
  obtain ⟨i,l,μ,tag,eq,prep⟩ := h
  have mem : c.owner d ∈ c.current r := by cases d <;> simp [owner,current]
  unfold carriers at prep
  rw [embed_mem mem fit] at prep
  have s := Seeds.Seeded.line (D := D) prep u.band
  rw [band_origin A c nd,eq] at s
  have same : c.sign d = Seeds.orient (c.vertical (c.owner d)) := rfl
  rw [run_origin A c hu,offset,length,(row_slots hu).1]
  dsimp only
  have inside : (c.owner d).chunk < j := by rw [tag]; exact i.2.isLt
  rw [dif_pos inside,dif_pos inside,same]
  have band : Reading.block
      (A (c.owner d).side ⟨(c.owner d).chunk,inside⟩) (c.owner d).band =
      Reading.block (A i.1 i.2) l := by
    revert inside
    rw [tag]
    intro
    rfl
  rw [band]
  exact s

theorem entry_signed {r : List Slot} (nd : (c.current r).Nodup)
    (fit : P.a + width (volume A) (c.current r) ≤ N)
    (hx : Chunks.AtSeed D A (c.current r) c.move.x (c.vertical c.move.x) z)
    (hy : Chunks.AtSeed D A (c.current r) c.move.y (c.vertical c.move.y) z)
    {u : Slot} (hu : u ∈ c.entry v) :
    SignedAt D (start (c.length A) u (c.base A) (c.entry v)) (c.length A u) (c.sign u.side) z := by
  rcases List.mem_append.mp hu with l|l
  · exact c.first_signed A nd fit l hx
  · exact c.first_signed A nd fit l hy

def before (D : Action N X) (ms : List Move) (z : X → ℂ) :=
  D (run N (c.length A) (c.base A) ms).perm z

theorem operands (law : Law D) (mix : c.Mixed)
    {r : List Slot} (nd : (c.current r).Nodup)
    (fit : P.a + width (volume A) (c.current r) ≤ N)
    (hx : Chunks.AtSeed D A (c.current r) c.move.x (c.vertical c.move.x) z)
    (hy : Chunks.AtSeed D A (c.current r) c.move.y (c.vertical c.move.y) z)
    {ms ns : List Move} {p : List Slot} {x y : Slot}
    (call : c.ribbons v = ms ++ ⟨p,x,y⟩ :: ns) :
    let a := c.base A + width (c.length A) p
    let input := c.before A D ms z
    c.sign x.side ≠ c.sign y.side ∧
    SignedAt D a (c.length A x) (c.sign x.side) input ∧
    SignedAt D (a+c.length A x) (c.length A y) (c.sign y.side) input := by
  have tr := c.ribbons_trace v
  rw [call] at tr
  obtain ⟨part,tail⟩ := tr.split
  obtain ⟨l,eq⟩ := tail.head
  rw [eq] at part
  have uni := part.perm.nodup_iff.mp (c.entry_unique v)
  have at_run (u : Slot) (mem : u ∈ p ++ x :: y :: l) :=
    part.signedAt (c.entry_unique v) (c.entry_fit A fit) law (part.perm.mem_iff.mpr mem)
      (c.entry_signed A nd fit hx hy (part.perm.mem_iff.mpr mem))
  have u := at_run x (by simp)
  have v' := at_run y (by simp)
  let a := c.base A + width (c.length A) p
  have left : Loc (c.length A) x 0 (c.base A) (p ++ x :: y :: l) a := by
    rw [loc_append];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  have right : Loc (c.length A) y 0 (c.base A) (p ++ x :: y :: l) (a+c.length A x) := by
    rw [loc_append];right;rw [Loc];right;rw [Loc];left;exact ⟨rfl,rfl⟩
  rw [start_eq left uni] at u
  rw [start_eq right uni] at v'
  have hm : (Move.mk p x y) ∈ c.ribbons v := by rw [call];simp
  exact ⟨c.ribbon_signs mix hm,u,v'⟩

end Fourier.Secondary.Crossing
