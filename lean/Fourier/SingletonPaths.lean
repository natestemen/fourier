import Fourier.SingletonSquare

/-!
# Order independence of the geometric circuit

An available crossing can be moved to the front of any route containing
it. At each step the two available corners form a commuting square.
This proves equality of the full linear maps, including arbitrary
reindexings of the remaining matching table.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Arbitrary
open Geometry Edge Strip BandKernel.Transport

variable {n : ℕ} {a b d e : Frontier} {c t : Cell} {cs ds es ts : List Cell}
  (s : Orientation)

theorem pull (p : Route n a cs d) (u : Adjacent n c a b) (mem : c ∈ cs)
    (nd : a.Nodup) (fr : (cs ++ ds).Nodup) :
    ∃ (ts : List Cell) (q : Route n b ts d) (perm : cs.Perm (c::ts)),
      ∀ v : Space s a (cs ++ ds),
        circuit s p nd fr v = circuit s (.cons u q) nd ((perm.append_right ds).nodup_iff.mp fr)
          (wire s a (perm.append_right ds) v) := by
  induction p generalizing b with
  | nil => simp at mem
  | @cons a m d t cs h p ih =>
    by_cases same : t = c
    · subst t
      cases h.deterministic u
      refine ⟨cs,p,List.Perm.refl _,fun v => ?_⟩
      rw [wire_id]
    obtain ⟨f,w,z⟩ := square h u same
    have ht := List.nodup_cons.mp fr
    obtain ⟨ts,q,perm,eq⟩ := ih w ((List.mem_cons.mp mem).resolve_left (Ne.symm same))
      (h.perm.nodup_iff.mp nd) ht.2
    let pe : (cs ++ ds).Perm (c::(ts ++ ds)) := perm.append_right ds
    let re : (t::cs).Perm (c::t::ts) := (perm.cons t).trans (List.Perm.swap _ _ _)
    refine ⟨t::ts,.cons z q,re,fun v => ?_⟩
    have hfr : t ∉ c::(ts ++ ds) := mt pe.mem_iff.mpr ht.1
    have hft : c ∉ ts ++ ds := (List.nodup_cons.mp (pe.nodup_iff.mp ht.2)).1
    have jump := stage_swap s h u w z nd same hfr hft (wire s a (pe.cons t) v)
    rw [stage_wire s h nd pe ht.1,wire_comp] at jump
    rw [circuit_cons s h p,eq,circuit_cons s w q,circuit_cons s u (.cons z q),circuit_cons s z q]
    exact congrArg (circuit s q _ _) jump

theorem independent (p : Route n a cs b) (q : Route n a es b)
    (perm : cs.Perm es) (nd : a.Nodup) (fr : (cs ++ ds).Nodup)
    (v : Space s a (cs ++ ds)) :
    circuit s p nd fr v =
      circuit s q nd ((perm.append_right ds).nodup_iff.mp fr)
        (wire s a (perm.append_right ds) v) := by
  induction p generalizing es with
  | nil =>
    have e : es = [] := List.eq_nil_of_length_eq_zero perm.length_eq.symm
    subst es
    cases q
    rw [wire_id]
  | @cons a m d c cs h p ih =>
    obtain ⟨ts,r,re,he⟩ := pull s q h (perm.mem_iff.mp List.mem_cons_self) nd
      ((perm.append_right ds).nodup_iff.mp fr)
    have e : cs.Perm ts := (perm.trans re).cons_inv
    have f := List.nodup_cons.mp fr
    have hn := h.perm.nodup_iff.mp nd
    rw [he,wire_comp,circuit_cons s h p, circuit_cons s h r,ih r e hn f.2]
    exact congrArg (circuit s r hn _) (stage_wire s h nd (e.append_right ds) f.1 v).symm

theorem tail_order (p : Route n a cs b) (nd : a.Nodup) (fr : (cs ++ ds).Nodup)
    (e : ds.Perm es) (v : Space s a (cs ++ ds)) :
    circuit s p nd ((e.append_left cs).nodup_iff.mp fr) (wire s a (e.append_left cs) v) =
      wire s b e (circuit s p nd fr v) := by
  induction p with
  | nil =>
    rw [circuit_nil s n,circuit_nil s n]
    rfl
  | @cons a b d c cs u p ih =>
    have f := List.nodup_cons.mp fr
    rw [circuit_cons s u p,circuit_cons s u p]
    have h := stage_wire s u nd (e.append_left cs) f.1 v
    erw [h,ih (u.perm.nodup_iff.mp nd) f.2]

theorem reassoc (cs ds es : List Cell) :
    (cs ++ (ds ++ es)).Perm ((cs ++ ds) ++ es) := by
  rw [List.append_assoc]

theorem joined (p : Route n a cs b) (q : Route n b ds d)
    (nd : a.Nodup) (fr : (cs ++ (ds ++ es)).Nodup) (v : Space s a (cs ++ (ds ++ es))) :
    circuit s (p.append q) nd ((reassoc cs ds es).nodup_iff.mp fr)
        (wire s a (reassoc cs ds es) v) =
      circuit s q (p.perm.nodup_iff.mp nd) fr.of_append_right (circuit s p nd fr v) := by
  induction p with
  | nil =>
    rw [circuit_nil s n]
    rfl
  | @cons a b m c cs u p ih =>
    have f := List.nodup_cons.mp fr
    erw [circuit_cons s u (p.append q),circuit_cons s u p,
      stage_wire s u nd (reassoc cs ds es) f.1 v,ih q (u.perm.nodup_iff.mp nd) f.2]

theorem one (adj : Adjacent n c a b) (nd : a.Nodup) (fr : (c::ds).Nodup)
    (v : Space s a (c::ds)) :
    circuit s (cs := [c]) (ds := ds) (.cons adj (.nil _)) nd fr v =
      stage s adj nd (List.nodup_cons.mp fr).1 v := by
  rw [circuit_cons s adj (.nil b),circuit_nil s n]
  rfl

end Fourier.RectangleSchedule.UnitGrid.Arbitrary
