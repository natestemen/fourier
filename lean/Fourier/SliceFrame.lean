import Fourier.SliceBits

/-!
# Inside and outside the active interval

The small frontier may be any reachable shuffle. Exterior vertices
come from the final label and never move. Both boundary vertices
belong to both descriptions.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Slice.Place
open Edge Geometry Strip
variable {n r q i : ℕ} {a b : Frontier} {cs : List Cell} {c : Cell} {e : Edge}
    {s : Orientation} (P : Place n r q)

theorem at_edge (he : a[i]? = some e) :
    (P.frame a)[P.pre.length+i]? = some (P.edge e) := by
  have hi := (List.getElem?_eq_some_iff.mp he).choose
  rw [frame,List.append_assoc,List.getElem?_append_right (by omega),Nat.add_sub_cancel_left,
    List.getElem?_append_left (by simpa using hi),List.getElem?_map,he]
  rfl

theorem middle (h : (P.frame a)[i]? = some e) (l : P.pre.length ≤ i)
    (u : i < P.pre.length+a.length) :
    ∃ x, a[i-P.pre.length]? = some x ∧ e = P.edge x := by
  rw [frame,List.append_assoc,List.getElem?_append_right l,
    List.getElem?_append_left (by simp;omega),List.getElem?_map] at h
  exact (Option.map_eq_some_iff.mp h).imp fun _ w => ⟨w.1,w.2.symm⟩

theorem exterior (len : a.length = b.length) (h : (P.frame a)[i]? = some e)
    (out : i < P.pre.length ∨ P.pre.length+a.length ≤ i) :
    (P.frame b)[i]? = some e ∧ (e ∈ P.pre ∨ e ∈ P.post) := by
  rcases out with l|u
  · rw [frame,List.append_assoc,List.getElem?_append_left l] at h ⊢
    exact ⟨h,Or.inl (List.mem_of_getElem? h)⟩
  · rw [frame,List.getElem?_append_right (by simp;omega),List.length_append,List.length_map] at h ⊢
    rw [← len]
    exact ⟨h,Or.inr (List.mem_of_getElem? h)⟩

theorem outside (v : P.Valid) (av : Ready r q a cs) (he : e ∈ P.pre ∨ e ∈ P.post)
    (c : Cell) (hc : c ∈ cs) :
    e ≠ row (P.cell c).1 ∧ e ≠ col (P.cell c).2 := by
  obtain ⟨u,f,_⟩ := av
  have m : c ∈ cells r q := by rw [f];exact List.mem_append_right _ hc
  have h : e ∉ (initial r q).map P.edge := by
    intro w
    obtain ⟨p,_,l⟩ := List.nodup_append.mp v.1
    exact he.elim (fun z => (List.nodup_append.mp p).2.2 _ z _ w rfl)
      (fun z => l _ (List.mem_append_right _ w) _ z rfl)
  obtain ⟨x,y⟩ := mem_cells.mp m
  exact ⟨fun t => h (List.mem_map.mpr ⟨row c.1,by simp [initial,rows,x],t.symm⟩),
    fun t => h (List.mem_map.mpr ⟨col c.2,by simp [initial,cols,y],t.symm⟩)⟩

abbrev Exit (P : Place n r q) (s : Orientation) := (grid s).Cut (P.frame (finalPath r q)) P.tail
variable (Y : P.Exit s)

def active : Geometry where
  left := Y.shape P.pre.length
  right := Y.shape (P.pre.length+(r+q))
  capacity e := 1 - hits Y.bits (P.edge e)
  sign := (grid s).sign

theorem signs : (P.active Y).Opposite r q := fun _ _ _ _ => rfl

theorem end_length (r q : ℕ) : (finalPath r q).length = r+q := by
  simp [finalPath,cols,rows,Nat.add_comm]

theorem available (he : e ∈ finalPath r q) : hits Y.bits (P.edge e) ≤ 1 := by
  obtain ⟨i,hi⟩ := List.mem_iff_getElem?.mp he
  exact (Y.link _ _ (P.at_edge hi)).fits

theorem occurs (av : Ready r q a cs) (he : a[i]? = some e) : e ∈ finalPath r q := by
  obtain ⟨_,_,t⟩ := av
  exact (traverse r q).perm.mem_iff.mp (t.perm.mem_iff.mpr (List.mem_of_getElem? he))

variable (x : (P.active Y).Cut a cs)

def stitch (j : ℕ) : YoungDiagram :=
  if P.pre.length ≤ j ∧ j ≤ P.pre.length+(r+q) then x.shape (j-P.pre.length)
  else Y.shape j

theorem inner (hi : i ≤ r+q) : P.stitch Y x (P.pre.length+i) = x.shape i := by
  rw [stitch,if_pos (by omega),Nat.add_sub_cancel_left]

theorem outer (len : a.length = r+q) (hi : i ≤ P.pre.length ∨ P.pre.length+(r+q) ≤ i) :
    P.stitch Y x i = Y.shape i := by
  unfold stitch
  split
  · rcases hi with h|h
    · rw [Nat.sub_eq_zero_of_le h,x.start,show i = P.pre.length by omega];rfl
    · rw [x.finish _ (by omega),show i = P.pre.length+(r+q) by omega];rfl
  · rfl

end Fourier.RectangleSchedule.UnitGrid.Slice.Place
