import Fourier.StaircaseExchangeBankShape

/-!
# Public removal of the active field and hit

The same two addresses work on both sides of the cell, for every
geometry and also when the physical row is masked.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Exchange.OpenRun.Padding
open RectangleSchedule RectangleSchedule.Geometry RectangleSchedule.UnitGrid.Chunks CliffordT

variable {c m q : ℕ} {a b : Frontier} {B : Banks c} {s : Array.Slot}
    {xs : List Array.Slot} {u v : Frame}

def clear (s : Array.Slot) (xs : List Array.Slot) (x : Bits (file m c q)) :
    Bits (file m c q) :=
  Fin.append (fun i : Fin (2*c*q) =>
    if i.val = xs.length then false else x (i.castAdd _))
    (Binary.fields fun i : Fin (2*c+q) => fun j : Fin (vertexSize m) =>
      if i.val = pin c s then false else
        x (Fin.natAdd (2*c*q) (finProdFinEquiv (i,j))))

theorem clear_eq {cs es : List Cell} {zs : List Array.Slot} {g : Geometry} {l : Frontier}
    (x : g.Cut l cs) (f : ℕ → YoungDiagram) (T : BitTable es)
    (hits : ∀ i : Fin (2*c*q), i.val ≠ xs.length → pending B q zs x.bits i = pending B q xs T i)
    (fixed : ∀ i, i ≠ pin c s → x.shape (address B b i) = f (address B a i)) :
    clear s xs (record B q m b zs x) =
      Fin.append (pending B q xs T) (trimmed B q m a s f) := by
  unfold clear record trimmed spine
  refine congrArg₂ Fin.append (funext fun i => ?_) (congrArg Binary.fields (funext fun i => ?_))
  · rw [Fin.append_left]
    split
    · next e => exact (pending_off B T i e.symm.le).symm
    · next e => exact hits _ e
  · funext j
    rw [Fin.append_right,Binary.field_at]
    by_cases h : i.val = pin c s
    · simp only [h,if_true]
    · simp only [if_neg h,Function.comp_apply,fixed _ h]

theorem stable {w : Tick m u v} (h : Here B s a b w) (i : ℕ) (ne : i ≠ pin c s) :
    address B a i = address B b i := by
  obtain ⟨l,d,e,ha,hb⟩ := h.pos
  rw [ha,hb]
  exact (outside B _ _ i (by unfold pin at ne;omega)).1

variable {S : Sweep.Site m}

theorem fixed (h : Here B s a b (.cell S)) (i : ℕ) (ne : i ≠ pin c s) :
    address B a i ≠ Spectators.middle S+1 := by
  obtain ⟨l,d,e,ha,_⟩ := h.pos
  rw [(h.aligned ha).1,ha]
  exact (outside B _ _ (j := (unmasked c s).2) i (by unfold pin at ne;omega)).2.resolve_left
    (by rw [h.hit.1];simp)

theorem input (h : Here B s a b (.cell S)) (hits : xs.filterMap (actual B) = S.todo)
    (z : S.Live) (i : (physicalTile z.val).Source) :
    clear s xs (record B q m a (s::xs) (S.crossing.incoming ⟨z.val,i⟩)) =
      tag B q a s xs (.cell S) z := by
  refine clear_eq _ z.val.val.shape z.val.val.bits (fun k ne => ?_) (fun k ne => ?_)
  · rw [pending_before h hits z i k,if_neg ne]
  · exact Function.update_of_ne (fixed h k ne) _ _

theorem output (h : Here B s a b (.cell S)) (xs : List Array.Slot)
    (z : S.Live) (i : (physicalTile z.val).Target) :
    clear s xs (record B q m b xs (S.crossing.outgoing ⟨z.val,i⟩)) =
      tag B q a s xs (.cell S) z := by
  refine clear_eq _ z.val.val.shape z.val.val.bits (fun _ _ => rfl) (fun k ne => ?_)
  rw [← stable h k ne]
  exact Function.update_of_ne (fixed h k ne) _ _

theorem inactive (h : Here B s a b (.idle (m := m) u)) (xs : List Array.Slot) (x : u.Key) :
    clear s xs (record B q m a (s::xs) x) = tag B q a s xs (.idle (m := m) u) x ∧
    clear s xs (record B q m b xs x) = tag B q a s xs (.idle (m := m) u) x := by
  refine ⟨clear_eq x x.shape x.bits (fun i _ => congrFun (pending_idle h x.bits) i)
    (fun _ _ => rfl),clear_eq x x.shape x.bits (fun _ _ => rfl) ?_⟩
  exact fun i ne => congrArg x.shape (stable h i ne).symm

end Fourier.Staircase.Exchange.OpenRun.Padding
