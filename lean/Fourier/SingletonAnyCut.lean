import Fourier.SingletonPaths

/-!
# Physical singleton transform at every reachable cut

The same prefix unitary is obtained for any legal ordering of its cells.
The complement may be stored in any order. Both statements keep the
actual shapes and pending names, not a history of crossings.
-/

noncomputable section
open scoped Classical ComplexConjugate
namespace Fourier.RectangleSchedule.UnitGrid
open Geometry Young Strip BandKernel.Transport Arbitrary

variable {n : ℕ} {a b : Frontier} {cs ds es ts : List Cell} {c : Cell}
    (s : Orientation)

namespace Arbitrary

theorem wire_unitary (a : Frontier) (p : cs.Perm ds) (v w : Space s a cs) :
    (∑ y, conj (wire s a p v y) * wire s a p w y) = ∑ x, conj (v x) * w x := by
  rw [← Equiv.sum_comp (orderEquiv (grid s) a p)]
  simp only [wire_apply]

theorem stage_unitary (adj : Adjacent n c a b) (nd : a.Nodup) (fr : c ∉ cs)
    (v w : Space s a (c::cs)) :
    (∑ y, conj (stage s adj nd fr v y) * stage s adj nd fr w y) =
      ∑ x, conj (v x) * w x := by
  let sw := location adj nd
  letI := spectatorFintype sw (grid s) cs
  letI : Fintype (swap (g := grid s) sw rfl fr).Sector := by
    change Fintype ((grid s).ActiveSector a c cs (vertex n c-1))
    infer_instance
  exact (swap (g := grid s) sw rfl fr).isometry v w

theorem circuit_unitary (p : Route n a cs b) (nd : a.Nodup) (fr : (cs ++ ds).Nodup)
    (v w : Space s a (cs ++ ds)) :
    (∑ y, conj (circuit s p nd fr v y) * circuit s p nd fr w y) =
      ∑ x, conj (v x) * w x := by
  induction p with
  | nil =>
    rw [circuit_nil s n,circuit_nil s n]
    rfl
  | cons u p ih =>
    rw [circuit_cons s u p,circuit_cons s u p,ih,stage_unitary]
    rfl

theorem on_segment (p : Route n a cs b) (t : Segment n n ds a cs b)
    (nd : a.Nodup) (fr : (cs ++ ds).Nodup) (v : Space s a (cs ++ ds)) :
    circuit s p nd fr v = t.product (compressed (splits (signs s n))) v := by
  induction t with
  | nil => cases p; exact circuit_nil s n nd fr v
  | cons av u t ih =>
    cases p with
    | cons w p =>
      cases u.deterministic w
      rw [circuit_cons s u p,ih p,Segment.product,LinearMap.comp_apply]
      rfl

def byRoute (p : Route n (initial n n) ds a) (e : (cells n n).Perm (ds ++ cs)) :
    (GroupN n → ℂ) ≃ₗ[ℂ] Space s a cs :=
  ((renameSpace (native s n).symm).trans (wire s (initial n n) e)).trans
    (circuit s p (initial_nodup n n) (e.nodup_iff.mp (RectangleSchedule.unique n n)))

theorem byRoute_eq (p : Route n (initial n n) ds a) (q : Route n (initial n n) es a)
    (e : (cells n n).Perm (ds ++ cs)) (f : (cells n n).Perm (es ++ cs)) :
    byRoute s p e = byRoute s q f := by
  have perm := (List.perm_append_right_iff cs).mp (e.symm.trans f)
  apply LinearEquiv.ext
  intro v
  simp only [byRoute,LinearEquiv.trans_apply]
  rw [independent s p q perm,wire_comp]

end Arbitrary

def anyCut (av : Reachable n a cs) : (GroupN n → ℂ) ≃ₗ[ℂ] Space s a cs :=
  byRoute s av.choose_spec.2 av.choose_spec.1

theorem anyCut_path (av : Reachable n a cs) (p : Route n (initial n n) ds a)
    (e : (cells n n).Perm (ds ++ cs)) : anyCut s av = byRoute s p e :=
  byRoute_eq s _ _ _ _

theorem anyCut_unitary (av : Reachable n a cs) (v w : GroupN n → ℂ) :
    (∑ y, conj (anyCut s av v y) * anyCut s av w y) = ∑ x, conj (v x) * w x := by
  simp only [anyCut,byRoute,LinearEquiv.trans_apply]
  rw [circuit_unitary,wire_unitary,← Equiv.sum_comp (native s n)]
  rfl

theorem anyCut_relist (av : Reachable n a cs) (e : cs.Perm es) (v : GroupN n → ℂ) :
    anyCut s (av.relist e) v = wire s a e (anyCut s av v) := by
  obtain ⟨d,eq,p⟩ := av
  rw [anyCut_path s _ p (eq.trans (e.append_left d)),anyCut_path s _ p eq]
  simp only [byRoute,LinearEquiv.trans_apply]
  rw [← tail_order s p _ _ e,wire_comp]

theorem anyCut_route (av : Reachable n a (ds ++ cs)) (p : Route n a ds b)
    (v : GroupN n → ℂ) :
    anyCut s (av.traverse p) v = circuit s p av.nodup av.distinct (anyCut s av v) := by
  obtain ⟨d,e,q⟩ := av
  rw [anyCut_path s _ (q.append p) (e.trans (reassoc d ds cs)),anyCut_path s _ q e]
  simp only [byRoute,LinearEquiv.trans_apply]
  rw [← joined s q p,wire_comp]

theorem anyCut_step (av : Reachable n a (c::cs)) (adj : Adjacent n c a b)
    (v : GroupN n → ℂ) :
    anyCut s (av.advance adj) v =
      stage s adj av.nodup (List.nodup_cons.mp av.distinct).1 (anyCut s av v) := by
  have h := anyCut_route s (ds := [c]) (cs := cs) av (.cons adj (.nil _)) v
  rw [Arbitrary.one] at h
  exact h

theorem anyCut_public (av : Ready n n a cs) :
    anyCut s (.of_ready av) = cutMap s av := by
  obtain ⟨d,e,p⟩ := av
  obtain ⟨t⟩ := p.segment (ds := cs) (q := n) (e ▸ ready_initial n n)
  apply LinearEquiv.ext
  intro v
  rw [anyCut_path s _ p (List.Perm.of_eq e),cutMap_eq s le_rfl,
    atCut_prefix s le_rfl _ t e]
  simp only [byRoute,LinearEquiv.trans_apply]
  rw [on_segment s p t]
  have ex : (v ∘ retype s (le_refl n)) ∘ sourceAt s le_rfl = v ∘ native s n := by
    funext x
    have aux {u w : ℕ} (a : u = w) (b : w = n) (t : GroupN u) :
        Equiv.cast (congrArg GroupN b) (Equiv.cast (congrArg GroupN a) t) =
          Equiv.cast (congrArg GroupN (a.trans b)) t := by
      subst u w; rfl
    exact congrArg v (aux ((grid s).rank_rest le_rfl) (total_rank s le_rfl) (source s n x))
  rw [ex]
  have eq {as bs : List Cell} (h : as = bs) :
      wire s (initial n n) (List.Perm.of_eq h) =
        renameSpace ((grid s).transport (a := initial n n) rfl h) := by
    subst bs
    ext v x
    rfl
  rw [eq]
  rfl

end Fourier.RectangleSchedule.UnitGrid
