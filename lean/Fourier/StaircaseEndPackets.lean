import Fourier.StaircaseEndDelta

/-!
# Every active packet bit is in the grouped output

Packet addressing uses the hand-off's actual selected support. No
run slot is allocated above the minimum of a line's reservation and
the public bound on distinct rows.
-/

noncomputable section
namespace Fourier.Staircase.Profile.EdgeScan.Group
open RectangleSchedule RectangleSchedule.Geometry CliffordT Unsigned Strip
open Sweep Sweep.Mobile.MeetingEdge Finset

variable {n b h N p t r q : ℕ} {a : FiniteExterior.Plan} {u : Scope n}
    (B : Boxes n a.d h) (s : Orientation) (bound : b+h < 2^a.d)
    (mem : (B.batch s bound).free ⊆ u)

include mem in
theorem Boxes.packet_bit (j : Fin (length a h)) :
    digit u (a.d+1) (fun x => packet a h b s (B.shape x) j) := by
  obtain ⟨⟨r,e⟩,loc⟩ := Rebuild.located j
  cases e with
  | inl d =>
    refine ⟨_,a.d,d,Nat.le_succ _,B.amount s bound mem r,fun x => ?_⟩
    change raw a h b s (B.shape x) (wire a h j) = _
    rw [← loc,Rebuild.header]
  | inr e =>
    obtain ⟨low,i,w,d⟩ := e
    refine ⟨_,a.d,d,Nat.le_succ _,B.entry s bound i mem r low w,fun x => ?_⟩
    change raw a h b s (B.shape x) (wire a h j) = _
    rw [← loc,Rebuild.entry]
    rfl

variable {R : Shelf a b r q} {H : Geometry} {f : Frontier} {cs : List Cell}

abbrev Line (r q : ℕ) := Fin (initial r q).length
def name (i : Line r q) := (initial r q).get i
def size (R : Shelf a b r q) (i : Line r q) := R.full (name i)

theorem limits (R : Shelf a b r q) :
    (∑ i, (size R i+1)) ≤ 4*b := by
  have eq : (∑ i, size R i) = ((initial r q).map R.full).sum := by
    rw [← List.sum_ofFn]
    exact congrArg List.sum ((List.map_ofFn (g := R.full) (f := (initial r q).get)).symm.trans
      (congrArg (List.map R.full) (List.ofFn_get _)))
  rw [sum_add_distrib,eq,sum_const,card_univ,Fintype.card_fin]
  have := R.budget
  have h : (initial r q).length ≤ 2*b := by rw [span (ready_initial _ _)];exact R.count
  rw [smul_eq_mul,mul_one]
  omega

theorem single (R : Shelf a b r q) (i : Line r q) : size R i ≤ 2*b := by
  apply le_trans _ R.budget
  exact List.single_le_sum (fun _ _ => Nat.zero_le _) _ (List.mem_map.mpr ⟨_,List.get_mem _ i,rfl⟩)

variable (av : Ready r q f cs) (room : Store.count H f ≤ 2*b) (matchup : H.capacity = R.full)
    (width : sizeBits b ≤ a.d) (limit : 3*b < 2^a.d)

include av matchup width in
theorem available (i : Line r q) : ∃ B : Boxes (storeSize b) a.d (size R i),
    B.shape = fun x => Reserve.recoverAt room x (name i) := by
  have e : name i ∈ f := by
    obtain ⟨_,_,route⟩ := av
    exact route.perm.mem_iff.mp (List.get_mem _ i)
  rw [size,← matchup]
  exact at_edge room width (name i) e

def boxes (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (matchup : H.capacity = R.full) (width : sizeBits b ≤ a.d) (i : Line r q) :=
  (available (R := R) av room matchup width i).choose

include limit in
theorem small (i : Line r q) : b+size R i < 2^a.d := by
  have := single R i
  omega

def rows (av : Ready r q f cs) (room : Store.count H f ≤ 2*b)
    (matchup : H.capacity = R.full) (width : sizeBits b ≤ a.d) (limit : 3*b < 2^a.d)
    (i : Line r q) :=
  (boxes av room matchup width i).batch (H.sign (name i)) (small (R := R) limit i)

theorem column (i : Line r q) (j : Fin (R.bits (name i))) :
    digit (pool (rows av room matchup width limit)) (a.d+1)
      (fun x => packet a (R.full (name i)) b (H.sign (name i))
        (Reserve.recoverAt room x (name i)) j) := by
  let C := boxes av room matchup width i
  have e : C.shape = fun x => Reserve.recoverAt room x (name i) :=
    (available (R := R) av room matchup width i).choose_spec
  have eq (x) : Reserve.recoverAt room x (name i) = C.shape x := (congrFun e x).symm
  simp only [eq]
  apply C.packet_bit (H.sign (name i)) (small (R := R) limit i) _ j
  intro f h
  exact ⟨i,h⟩

end Fourier.Staircase.Profile.EdgeScan.Group
