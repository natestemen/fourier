import Fourier.PrimaryPlans
import Fourier.PrimaryBoardBounds

/-!
# Public order and corner bound for secondary exterior gates

The word is the flattened stage traversal, each band crossing expanded
into its own physical run order. It is independent of every saved shape,
including the length of the active interval. The reserved slots after
the word are identities.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Layout DiagramWindow
open DiagramWindow.Ribbon (Mid Component Thin)

structure ActiveSite where
  band : Crossing
  piece : Move

def lineSites (v : ℕ) (c : Crossing) := (c.ribbons v).map (ActiveSite.mk c)

def activeSites (b : ℕ) :=
  (crossings (schedule (t b) (J (t b)))).flatMap (lineSites (u b))

theorem site_count (v : ℕ) (cs : List Crossing) (ok : ∀ c ∈ cs, c.Mixed) :
    (cs.flatMap (lineSites v)).length ≤ cs.length * v := by
  induction cs with
  | nil => simp
  | cons c cs ih =>
    rw [List.flatMap_cons,List.length_append,List.length_cons,Nat.succ_mul,Nat.add_comm _ v]
    refine Nat.add_le_add ?_ (ih (fun d hd => ok d (List.mem_cons_of_mem _ hd)))
    rw [lineSites,List.length_map,c.ribbon_count]
    exact c.cap (ok _ List.mem_cons_self) v

theorem activeSites_bound (b : ℕ) : (activeSites b).length ≤ activeSlots b := by
  apply (site_count _ _ (fun _ hc => all_mixed hc)).trans
  have e := congrArg List.length (forget (schedule (t b) (J (t b))))
  rw [List.length_map] at e
  rw [e]
  exact Nat.mul_le_mul_right _ (move_bound _ _)

def siteAt (b : ℕ) (i : Fin (activeSlots b)) := (activeSites b)[i.val]?

private theorem read_get (xs : List ActiveSite) {n : ℕ} (h : xs.length ≤ n)
    (i : Fin xs.length) : xs[(i.castLE h).val]? = some (xs.get i) :=
  List.getElem?_eq_getElem i.isLt

theorem siteAt_live {b : ℕ} (i : Fin (activeSites b).length) :
    siteAt b (i.castLE (activeSites_bound b)) = some ((activeSites b).get i) :=
  read_get _ (activeSites_bound b) i

theorem siteAt_idle {b : ℕ} (i : Fin (activeSlots b)) (h : (activeSites b).length ≤ i.val) :
    siteAt b i = none := List.getElem?_eq_none h

variable {b N n p r l v j a d : ℕ} {P : Plan n} {m : Task b}

theorem siteAt_mixed (i : Fin (activeSlots b)) {c : ActiveSite} (h : siteAt b i = some c) :
    c.band.sign c.piece.x.side ≠ c.band.sign c.piece.y.side := by
  have mem : c ∈ activeSites b := List.mem_of_getElem? h
  obtain ⟨band,hb,here⟩ := List.mem_flatMap.mp mem
  obtain ⟨piece,hp,rfl⟩ := List.mem_map.mp here
  exact band.ribbon_signs (all_mixed hb) hp

def ActiveSite.origin (c : ActiveSite) (A : Shapes P v j) :=
  c.band.base A + width (c.band.length A) c.piece.pre

theorem ActiveSite.late (c : ActiveSite) (A : Shapes P v j) :
    P.a ≤ c.origin A := by unfold origin Crossing.base;omega

theorem path_sub {K : Shape a} {B : Shape (a+l)} (t : Prefix.Path K l B) :
    K.val ≤ B.val := by
  induction t with
  | nil => exact le_rfl
  | snoc _ step ih => exact ih.trans step

theorem active_site {K : Shape a} {D : Shape d} {B : Shape (d+l)}
    (A : Shapes P v j) (i : Fin (activeSlots b)) {c : ActiveSite} (h : siteAt b i = some c)
    (origin : a = c.origin A) (sparse : Sparse N b P.a B.val)
    (suffix : Prefix.Path D l B) {s : ℕ}
    (R : Mid (c.band.sign c.piece.x.side) (c.band.sign c.piece.y.side) K D s) :
    Fintype.card (Component K.val D.val) ≤ (assign m N n p r (.inr (.inr i))).K := by
  have ne := siteAt_mixed i h
  have thin : Thin K.val D.val := by
    generalize c.band.sign c.piece.x.side = x at ne R
    generalize c.band.sign c.piece.y.side = y at ne R
    cases x <;> cases y <;> first | contradiction | skip
    · exact Ribbon.thin_of_first R.property.1 R.property.2
    · exact Ribbon.thin_of_last R.property.1 R.property.2
  apply assigned_active sparse thin (path_sub suffix)
  rw [K.property,origin]
  exact c.late A

end Fourier.Primary
