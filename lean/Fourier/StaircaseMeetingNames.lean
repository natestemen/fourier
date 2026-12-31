import Fourier.StaircaseMeetingCharge
import Fourier.StaircaseSweepManifest

/-!
# Fixed physical addresses for a moving cut

The physical array is indexed by edge names in their original order.
Neither the current frontier permutation nor the exterior sector changes
the number of wires assigned to a name.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Sweep.Mobile.MeetingEdge
open CliffordT RectangleSchedule RectangleSchedule.Geometry Strip

variable {r q b N p t n : ℕ} {a : FiniteExterior.Plan} {f : Frontier} {cs : List Cell}

/-- The full line widths and line count satisfy independent area bounds. -/
structure Shelf (a : FiniteExterior.Plan) (b r q : ℕ) where
  full : Edge → ℕ
  budget : ((initial r q).map full).sum ≤ 2*b
  count : r + q ≤ 2*b

namespace Shelf

variable (R : Shelf a b r q)

abbrev bits (e : Edge) := length a (R.full e)
def total := ∑ i : Fin (initial r q).length, R.bits ((initial r q).get i)
def width := bitReserve b + R.total

theorem size : R.width ≤ bitReserve b + 20*b*a.d := by
  have bound (es : List Edge) :
      (es.map R.bits).sum ≤ (2*es.length+8*(es.map R.full).sum)*a.d := by
    induction es with
    | nil => simp
    | cons e es ih =>
      rw [List.map_cons,List.sum_cons,List.length_cons,List.map_cons,List.sum_cons]
      apply (Nat.add_le_add (MeetingEdge.size a (R.full e)) ih).trans
      rw [← Nat.add_mul]
      exact Nat.mul_le_mul_right _ (by have := min_le_left (R.full e) a.K;omega)
  have hw : (initial r q).length = r + q := by simp [initial,RectangleSchedule.rows,RectangleSchedule.cols]
  unfold width total
  apply Nat.add_le_add_left
  rw [← List.sum_ofFn]
  change (List.ofFn (R.bits ∘ (initial r q).get)).sum ≤ _
  rw [← List.map_ofFn (g := R.bits) (f := (initial r q).get),List.ofFn_get]
  apply (bound _).trans
  rw [hw]
  exact Nat.mul_le_mul_right _ (by have := R.count;have := R.budget;omega)

def pack (pending : Bits (bitReserve b)) (F : ∀ e, Bits (R.bits e)) : Bits R.width :=
  Fin.append pending ((fun x : Σ i : Fin (initial r q).length,
    Fin (R.bits ((initial r q).get i)) => F _ x.2) ∘ finSigmaFinEquiv.symm)

def slot {e : Edge} (mem : e ∈ initial r q) : Fin (R.bits e) → Fin R.width := by
  let i := (initial r q).idxOf e
  let k : Fin (initial r q).length := ⟨i,List.idxOf_lt_length_iff.mpr mem⟩
  have eq : (initial r q).get k = e := List.idxOf_get _
  exact fun j => Fin.natAdd (bitReserve b)
    (finSigmaFinEquiv (n := fun l => R.bits ((initial r q).get l))
      ⟨k,Fin.cast (congrArg R.bits eq.symm) j⟩)

theorem at_slot (pending : Bits (bitReserve b)) (F : ∀ e, Bits (R.bits e))
    {e : Edge} (mem : e ∈ initial r q) :
    R.pack pending F ∘ R.slot mem = F e := by
  funext j
  let k : Fin (initial r q).length := ⟨_,List.idxOf_lt_length_iff.mpr mem⟩
  have eq : (initial r q).get k = e := List.idxOf_get _
  let D := finSigmaFinEquiv (n := fun l => R.bits ((initial r q).get l))
  let z := Sigma.mk (β := fun l => Fin (R.bits ((initial r q).get l)))
    k (Fin.cast (congrArg R.bits eq.symm) j)
  simp only [Function.comp_apply,pack,slot,Fin.append_right]
  change F ((initial r q).get (D.symm (D z)).1) (D.symm (D z)).2 = F e j
  rw [Equiv.symm_apply_apply]
  have move {x y : Edge} (t : x = y) (u : Fin (R.bits y)) :
      F x (Fin.cast (congrArg R.bits t.symm) u) = F y u := by subst y; rfl
  exact move eq j

theorem pending_eq {x y : Bits (bitReserve b)} {F G : ∀ e, Bits (R.bits e)}
    (eq : R.pack x F = R.pack y G) : x = y := by
  funext i
  simpa only [pack,Fin.append_left] using congrFun eq (i.castAdd R.total)

theorem slots_eq {x y : Bits (bitReserve b)} {F G : ∀ e, Bits (R.bits e)}
    (eq : R.pack x F = R.pack y G) {e : Edge} (mem : e ∈ initial r q) : F e = G e := by
  rw [← R.at_slot x F mem,← R.at_slot y G mem,eq]

variable {g : Geometry}

def blocks (x : g.Cut f cs) (e : Edge) : Bits (R.bits e) :=
  packet a (R.full e) b (g.sign e) (Store.change x (f.idxOf e))

def record (x : g.Cut f cs) :=
  R.pack (Store.pending (bitReserve b) x.bits) (R.blocks x)

theorem access (x : g.Cut f cs) (av : Ready r q f cs) (i : Fin f.length)
    (m : f.get i ∈ initial r q) :
    R.record x ∘ R.slot m =
      packet a (R.full (f.get i)) b (g.sign (f.get i)) (Store.change x i.val) := by
  rw [record,R.at_slot,blocks,List.get_idxOf av.nodup]

end Shelf

theorem member (av : Ready r q f cs) (i : Fin f.length) : f.get i ∈ initial r q := by
  obtain ⟨_,_,route⟩ := av
  exact route.perm.mem_iff.mpr (List.get_mem _ _)

theorem span (av : Ready r q f cs) : f.length = r+q := by
  obtain ⟨_,_,route⟩ := av
  simpa [initial,RectangleSchedule.rows,RectangleSchedule.cols] using route.perm.length_eq.symm

variable (W : Tile n) (A : W.Shapes) (d : Orientation) (fit : n ≤ b)

def quota : Edge → ℕ
  | .row i => W.reserved A d false i
  | .col i => W.reserved A d true i

theorem lengths (c : Bool) : W.runs A d c ≤ (W.side c).size := by
  let X := A c
  have endAt := line_end (sign d c) X
  have le (k : ℕ) (hk : k ≤ lineCount (sign d c) X) : k ≤ Contents.Reading.offset (sign d c) X.val k := by
    induction k with
    | zero => exact Nat.zero_le _
    | succ k ih =>
      rw [Contents.Reading.offset_next]
      exact Nat.add_le_add (ih (Nat.le_of_succ_le hk)) ((line_positive _ _ _).mp hk)
  exact (le _ le_rfl).trans_eq endAt

def shelf (a : FiniteExterior.Plan) : Shelf a b (W.runs A d false) (W.runs A d true) where
  full := quota W A d
  budget := by
    have u := (Nat.le_add_left _ _).trans ((W.side false).fit.trans fit)
    have v := (Nat.le_add_left _ _).trans ((W.side true).fit.trans fit)
    rw [initial,RectangleSchedule.rows,RectangleSchedule.cols,List.map_append,List.sum_append,
      List.map_reverse,List.sum_reverse,List.map_map,List.map_map]
    change (widths (sign d false) (A false)).sum + (widths (sign d true) (A true)).sum ≤ _
    rw [widths_sum,widths_sum,two_mul]
    exact Nat.add_le_add u v
  count := by
    rw [two_mul]
    exact Nat.add_le_add ((lengths W A d false).trans ((Nat.le_add_left _ _).trans ((W.side false).fit.trans fit)))
      ((lengths W A d true).trans ((Nat.le_add_left _ _).trans ((W.side true).fit.trans fit)))

theorem enough {s : Orientation} (Y : W.place.Exit s) (e : Edge) :
    (W.bundle Y A d).capacity e ≤ quota W A d e := by
  cases e <;> exact W.degree_bound Y A d _ _

end Fourier.Staircase.Sweep.Mobile.MeetingEdge
