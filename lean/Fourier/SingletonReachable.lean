import Fourier.SingletonCarrier
import Fourier.SingletonWeave

/-!
# Arbitrary orders of geometric singleton crossings

A reachable frontier carries a legal prefix and the complementary set of
cells. The order of the unprocessed table is arbitrary. Two distinct
available cells have disjoint incident edges and a common successor.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid
open Edge Geometry Young Strip BandKernel.Transport

variable {n k : ℕ} {a b d e : Frontier} {c t : Cell} {cs ds es : List Cell}

def Reachable (n : ℕ) (a : Frontier) (cs : List Cell) : Prop :=
  ∃ done, (cells n n).Perm (done ++ cs) ∧ Route n (initial n n) done a

namespace Reachable

theorem of_ready (av : Ready n n a cs) : Reachable n a cs := by
  obtain ⟨d,hd,r⟩ := av
  exact ⟨d,hd ▸ List.Perm.refl _,r⟩

theorem start (n : ℕ) : Reachable n (initial n n) (cells n n) := of_ready (ready_initial _ _)

theorem nodup (av : Reachable n a cs) : a.Nodup := by
  obtain ⟨_,_,h⟩ := av
  exact h.perm.nodup_iff.mp (initial_nodup _ _)

theorem distinct (av : Reachable n a cs) : cs.Nodup := by
  obtain ⟨_,h,_⟩ := av
  exact (h.nodup_iff.mp (RectangleSchedule.unique n n)).of_append_right

theorem relist (av : Reachable n a cs) (h : cs.Perm ds) : Reachable n a ds := by
  obtain ⟨d,p,r⟩ := av
  exact ⟨d,p.trans (h.append_left _),r⟩

theorem traverse (av : Reachable n a (cs ++ ds)) (p : Route n a cs b) :
    Reachable n b ds := by
  obtain ⟨u,h,r⟩ := av
  exact ⟨u ++ cs,by rw [List.append_assoc]; exact h,r.append p⟩

theorem advance (av : Reachable n a (c::cs)) (p : Adjacent n c a b) :
    Reachable n b cs := traverse (cs := [c]) av (.cons p (.nil _))

end Reachable

namespace Arbitrary

theorem at_equal (h : SwapAt c a b k) (g : SwapAt c a d k) : b = d := by
  apply List.ext_getElem?
  intro i
  by_cases e : i = k
  · subst i; rw [h.newFirst,g.newFirst]
  by_cases f : i = k+1
  · subst i; rw [h.newSecond,g.newSecond]
  exact (h.rest _ e f).symm.trans (g.rest _ e f)

instance : Subsingleton (Walk n ds a cs b) where
  allEq p q := by
    induction p with
    | nil => cases q; rfl
    | cons sw pos fr p ih =>
      cases q with
      | cons sw' pos' fr' q =>
        cases at_equal sw sw'
        rw [ih q]

theorem adjacent_of_pair (pos : 0 < vertex n c)
    (u : a[vertex n c - 1]? = some (row c.1)) (v : a[vertex n c]? = some (col c.2)) :
    ∃ b, Adjacent n c a b := by
  let l := vertex n c - 1
  let p := a.take l
  let q := a.drop (l+2)
  have h : l < a.length := List.getElem?_eq_some_iff.mp u |>.choose
  have e : p.length = l := by rw [show p = a.take l from rfl,List.length_take,min_eq_left h.le]
  have f : l+1 = vertex n c := Nat.sub_add_cancel pos
  have eq : a = p ++ row c.1 :: col c.2 :: q := by
    have hd : a.drop l = row c.1 :: a.drop (l+1) := List.drop_eq_getElem_cons h |>.trans
      (congrArg (· :: a.drop (l+1)) (List.getElem?_eq_some_iff.mp u).choose_spec)
    rw [← f] at v
    have ht : l+1 < a.length := (List.getElem?_eq_some_iff.mp v).choose
    have he : a.drop (l+1) = col c.2 :: a.drop (l+2) := List.drop_eq_getElem_cons ht |>.trans
      (congrArg (· :: a.drop (l+2)) (List.getElem?_eq_some_iff.mp v).choose_spec)
    exact (List.take_append_drop l a).symm.trans (congrArg (p ++ ·) (by rw [hd,he]))
  exact ⟨_,p,q,by omega,eq,rfl⟩

theorem distinct (u : Adjacent n c a b) (v : Adjacent n t a d) (ne : c ≠ t) :
    vertex n c + 1 < vertex n t ∨ vertex n t + 1 < vertex n c := by
  obtain ⟨hc,_,r₁,s₁,_⟩ := u.positions
  obtain ⟨ht,_,r₂,s₂,_⟩ := v.positions
  by_contra h
  rcases lt_trichotomy (vertex n c) (vertex n t) with l|e|l
  · rw [show vertex n t - 1 = vertex n c by omega,s₁] at r₂
    cases r₂
  · rw [e] at r₁ s₁
    exact ne (Prod.ext (row.inj (Option.some.inj (r₁.symm.trans r₂)))
      (col.inj (Option.some.inj (s₁.symm.trans s₂))))
  · rw [show vertex n c - 1 = vertex n t by omega,s₂] at r₁
    cases r₁

theorem remains (u : Adjacent n c a b) (v : Adjacent n t a d) (ne : c ≠ t) :
    ∃ e, Adjacent n t b e := by
  have dis := distinct u v ne
  have pos := v.positions.1
  apply adjacent_of_pair pos
  · rw [← u.spectator (by omega) (by omega)]
    exact v.positions.2.2.1
  · rw [← u.spectator (by omega) (by omega)]
    exact v.positions.2.2.2.1

theorem square (u : Adjacent n c a b) (v : Adjacent n t a d) (ne : c ≠ t) :
    ∃ e, Adjacent n t b e ∧ Adjacent n c d e := by
  obtain ⟨e,w⟩ := remains u v ne
  obtain ⟨f,z⟩ := remains v u ne.symm
  have dis := distinct u v ne
  have eq : e = f := by
    apply List.ext_getElem?
    intro i
    have A := u.positions.1
    have B := v.positions.1
    by_cases i₁ : i = vertex n c - 1 ∨ i = vertex n c
    · rw [← w.spectator (by omega) (by omega)]
      rcases i₁ with rfl|rfl
      · exact u.positions.2.2.2.2.1.trans z.positions.2.2.2.2.1.symm
      · exact u.positions.2.2.2.2.2.trans z.positions.2.2.2.2.2.symm
    by_cases i₂ : i = vertex n t - 1 ∨ i = vertex n t
    · rw [← z.spectator (by omega) (by omega)]
      rcases i₂ with rfl|rfl
      · exact w.positions.2.2.2.2.1.trans v.positions.2.2.2.2.1.symm
      · exact w.positions.2.2.2.2.2.trans v.positions.2.2.2.2.2.symm
    rw [← w.spectator (by omega) (by omega),← u.spectator (by omega) (by omega),
      ← z.spectator (by omega) (by omega),← v.spectator (by omega) (by omega)]
  exact ⟨e,w,eq.symm ▸ z⟩

end Arbitrary
end Fourier.RectangleSchedule.UnitGrid
