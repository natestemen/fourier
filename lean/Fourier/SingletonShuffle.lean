import Fourier.SingletonAnyCarrier

/-!
# Geometric characterization of arbitrary reachable cuts

A list of row and column edges encodes a cut precisely when it is a
shuffle in the prescribed directions and its unprocessed matching table
contains each row-before-column pair exactly once, in any order.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge

variable {n : ℕ} {a b d : Frontier} {c t : Cell} {cs ds : List Cell}

def Live (c : Cell) : Frontier → Prop
  | [] => False
  | x :: xs => (x = row c.1 ∧ col c.2 ∈ xs) ∨ Live c xs

namespace Live

theorem append (c : Cell) (a b : Frontier) :
    Live c (a ++ b) ↔ Live c a ∨ Live c b ∨ (row c.1 ∈ a ∧ col c.2 ∈ b) := by
  induction a with
  | nil => simp [Live]
  | cons x xs ih =>
    simp only [List.cons_append,Live,List.mem_append,List.mem_cons,ih]
    grind

theorem endpoints (h : Live c a) : row c.1 ∈ a ∧ col c.2 ∈ a := by
  induction a with
  | nil => contradiction
  | cons e es ih =>
    rw [Live] at h
    simp only [List.mem_cons]
    grind

theorem initial_iff : Live c (initial n n) ↔ c ∈ cells n n := by
  have nr : col c.2 ∉ rows n := by simp [rows]
  have nc : row c.1 ∉ cols n := by simp [cols]
  rw [initial,append,or_iff_right (fun h => nr h.endpoints.2),
    or_iff_right (fun h => nc h.endpoints.1),mem_cells]
  simp [rows,cols]

theorem exchanged (s : Adjacent n t a b) : Live c a ↔ c = t ∨ Live c b := by
  obtain ⟨p,q,_,rfl,rfl⟩ := s
  rw [append,append]
  simp only [Live,List.mem_cons,Prod.ext_iff]
  grind

theorem absent (s : Adjacent n t a b) (nd : a.Nodup) : ¬ Live t b := by
  obtain ⟨p,q,_,rfl,rfl⟩ := s
  have er : row t.1 ∉ p := fun h => (List.nodup_append.mp nd).2.2 _ h _
    List.mem_cons_self rfl
  have ec : col t.2 ∉ q := (List.nodup_cons.mp (List.nodup_cons.mp
    nd.of_append_right).2).1
  rw [append]
  have hp : ¬ Live t p := fun h => er h.endpoints.1
  have hq : ¬ Live t q := fun h => ec h.endpoints.2
  simp [Live,hp,hq,er,ec]

theorem through (p : Route n a cs b) : Live c a ↔ c ∈ cs ∨ Live c b := by
  induction p with
  | nil => simp
  | cons s _ ih => rw [exchanged s,ih,List.mem_cons,or_assoc]

theorem spent (p : Route n a cs b) (nd : a.Nodup) (h : c ∈ cs) : ¬ Live c b := by
  induction p with
  | nil => contradiction
  | cons s p ih =>
    rcases List.mem_cons.mp h with rfl|later
    · exact fun e => absent s nd ((through p).mpr (Or.inr e))
    · exact ih (s.perm.nodup_iff.mp nd) later

theorem unique (p : Route n a cs b) (nd : a.Nodup) : cs.Nodup := by
  induction p with
  | nil => exact List.nodup_nil
  | cons s p ih =>
    exact List.nodup_cons.mpr ⟨fun h => absent s nd ((through p).mpr (Or.inl h)),
      ih (s.perm.nodup_iff.mp nd)⟩

end Live

namespace Reachable

theorem shuffle (av : Reachable n a cs) : Shuffle n n a := by
  obtain ⟨_,_,h⟩ := av
  exact h.shuffle (initial_shuffle _ _)

theorem live (av : Reachable n a cs) : c ∈ cs ↔ Live c a := by
  obtain ⟨ds,e,p⟩ := av
  have h := (Live.initial_iff (n := n) (c := c)).trans e.mem_iff
  rw [Live.through p,List.mem_append] at h
  have nd := List.nodup_append.mp (e.nodup_iff.mp (RectangleSchedule.unique n n))
  by_cases hd : c ∈ ds
  · exact iff_of_false (fun hl => nd.2.2 c hd c hl rfl)
      (Live.spent p (initial_nodup _ _) hd)
  · simpa only [hd,false_or] using h.symm

theorem perm (av : Reachable n a cs) (hv : Reachable n a ds) : cs.Perm ds :=
  (List.perm_ext_iff_of_nodup av.distinct hv.distinct).mpr
    (fun _ => av.live.trans hv.live.symm)

theorem of_route (p : Route n (initial n n) ds a) (nd : cs.Nodup)
    (live : ∀ c, c ∈ cs ↔ Live c a) : Reachable n a cs := by
  have hd := initial_nodup n n
  have dis : (ds ++ cs).Nodup := by
    refine List.nodup_append.mpr ⟨Live.unique p hd, nd,?_⟩
    rintro c hc _ ht rfl
    exact Live.spent p hd hc ((live c).mp ht)
  refine ⟨ds,(List.perm_ext_iff_of_nodup (RectangleSchedule.unique _ _) dis).mpr ?_,p⟩
  intro c
  rw [← Live.initial_iff,Live.through p,List.mem_append,live]

theorem of_shuffle (h : Shuffle n n a) (nd : cs.Nodup)
    (live : ∀ c, c ∈ cs ↔ Live c a) : Reachable n a cs := by
  have w : Weave 0 n 0 n a := Weave.of_names (Nat.zero_le _) (Nat.zero_le _)
    (by simpa [List.range_eq_range'] using h.1)
    (by simpa [List.range_eq_range'] using h.2.1)
  have route := w.start [] [] (le_refl n) (by simp)
  rw [rowList_zero,colList_zero,List.nil_append,List.append_nil,List.nil_append,
    List.append_nil] at route
  obtain ⟨_,p,_,_⟩ := route
  exact of_route p nd live

theorem iff_shuffle : Reachable n a cs ↔ Shuffle n n a ∧ cs.Nodup ∧
    ∀ c, c ∈ cs ↔ Live c a :=
  ⟨fun av => ⟨av.shuffle,av.distinct,fun _ => av.live⟩,fun ⟨s,d,l⟩ => of_shuffle s d l⟩

/-- Reverse a legal suffix of a reachable frontier. -/
theorem back (av : Reachable n b ds) (p : Route n a cs b) :
    Reachable n a (cs ++ ds) := by
  have sh : Shuffle n n a := by
    induction p with
    | nil => exact av.shuffle
    | cons adj p ih =>
      have h := ih av
      obtain ⟨l,r,_,rfl,rfl⟩ := adj
      simpa [Shuffle,rowName,colName] using h
  have nd : a.Nodup := p.perm.nodup_iff.mpr av.nodup
  apply of_shuffle sh
  · refine List.nodup_append.mpr ⟨Live.unique p nd,av.distinct,?_⟩
    rintro c hc _ ht rfl
    exact Live.spent p nd hc (av.live.mp ht)
  · intro c
    rw [List.mem_append,Live.through p,av.live]

end Reachable
end Fourier.RectangleSchedule.UnitGrid
