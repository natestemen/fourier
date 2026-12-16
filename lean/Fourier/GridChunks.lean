import Fourier.ReadingEncounter
import Fourier.SingletonCarrier

/-!
# Public chunks on both axes of the singleton grid

The public widths depend only on the outer frame. Truncate the last
chunk and keep every later empty chunk, even in the zero-size sector.
The two axis actions and the actions on disjoint chunks commute at every
cut because each is transported through the same partial transform.
-/

noncomputable section
open scoped Classical
namespace Fourier.RectangleSchedule.UnitGrid.Chunks
open Geometry Contents.Reading.Bank Young Strip Layout Carrier.Circuit

variable {n b : ℕ} {a : Frontier} {cs : List Cell}

abbrev Key (b : ℕ) := Bool × Fin (chunks b)

def startAt (n b i : ℕ) := min n (i * w b)

def size (n b i : ℕ) := min (w b) (n - i * w b)

theorem consecutive (n b i : ℕ) :
    startAt n b i + size n b i = startAt n b (i+1) := by
  unfold size startAt
  rw [Nat.succ_mul]
  omega

theorem last (sch : Schedule b) (small : n ≤ b) : startAt n b (chunks b) = n := by
  have hw := sch.w_pos
  have hm := Nat.mod_lt (b + w b - 1) hw
  have hd := Nat.mod_add_div (b + w b - 1) (w b)
  unfold startAt chunks
  rw [Nat.mul_comm _ (w b)]
  omega

theorem total (sch : Schedule b) (small : n ≤ b) :
    ∑ i ∈ Finset.range (chunks b), size n b i = n := by
  have part (j : ℕ) : ∑ i ∈ Finset.range j, size n b i = startAt n b j := by
    induction j with
    | zero => simp [startAt]
    | succ j ih => rw [Finset.sum_range_succ,ih,consecutive]
  rw [part,last sch small]

def amount (n : ℕ) (p : Key b) := size n b p.2
def axis (p : Key b) : Axis := if p.1 then .columns else .rows

theorem fit (n : ℕ) (p : Key b) : amount n p ≤ w b := min_le_left _ _

def interval (n : ℕ) (p : Key b) : Slots n (amount n p) where
  offset := startAt n b p.2
  fit := (consecutive n b p.2).trans_le (min_le_left _ _)

theorem apart (n : ℕ) {p q : Key b} (h : p.2 < q.2) :
    (interval n p).offset + amount n p ≤ (interval n q).offset := by
  change startAt n b p.2 + size n b p.2 ≤ startAt n b q.2
  rw [consecutive]
  exact min_le_min_left n (Nat.mul_le_mul_right _ h)

theorem separated {p q : Key b} (h : p.2 < q.2)
    (f : GroupN (amount n p)) (g : GroupN (amount n q)) :
    (interval n p).perm f * (interval n q).perm g =
      (interval n q).perm g * (interval n p).perm f := by
  have hp := (interval n p).supported f
  have hq := (interval n q).supported g
  have gap := apart n h
  ext i
  simp only [Equiv.Perm.mul_apply]
  by_cases t : i.val < (interval n q).offset
  · have u := (hp.side (Or.inr gap) i).mpr t
    rw [hq i (Or.inl t),hq _ (Or.inl u)]
  · have u := mt (hq.side (Or.inl le_rfl) i).mp t
    rw [hp _ (Or.inr (gap.trans (le_of_not_gt u))),hp i (Or.inr (by omega))]

def family (b : ℕ) (s : Orientation) (av : Ready n n a cs) :
    Family (amount (b := b) n) ((grid s).Cut a cs) :=
  fun p => (interval n p).carrier (axis p) s av

theorem laws (s : Orientation) (av : Ready n n a cs) (p : Key b) :
    Law (family b s av p) :=
  (interval n p).carrier_law _ _ _

theorem independent (b : ℕ) (s : Orientation) (av : Ready n n a cs) :
    Independent (family b s av) := by
  intro p q ne f g v
  obtain ⟨z,rfl⟩ := (cutMap s av).surjective v
  simp only [family,Slots.carrier_at]
  apply congrArg (cutMap s av)
  by_cases eq : p.1 = q.1
  · have ax : axis p = axis q := by simp [axis,eq]
    have neq : p.2 ≠ q.2 := fun e => ne (Prod.ext eq e)
    rw [ax,← Axis.translate_mul,← Axis.translate_mul]
    rcases lt_or_gt_of_ne neq with lt|gt
    · rw [separated lt f g]
    · rw [separated gt g f]
  unfold axis
  cases h : p.1 <;> cases k : q.1 <;> simp [h,k] at eq
  all_goals simp [Axis.translate_col,Axis.translate_row,mul_assoc]

theorem natural (s : Orientation) {d : Frontier} {ds : List Cell}
    (p : Segment n n ds a cs d) (u : Ready n n a (cs ++ ds)) (v : Ready n n d ds)
    (i : Key b) :
    Across (family b s u i) (family b s v i) (p.product (compressed (splits (signs s n)))) :=
  (interval n i).natural_segment _ _ p u v

def keys (b : ℕ) : List (Key b) :=
  (List.finRange (chunks b)).map (Prod.mk false) ++
  (List.finRange (chunks b)).map (Prod.mk true)

theorem keys_size (b : ℕ) : (keys b).length = 2 * chunks b := by simp [keys,two_mul]

theorem all_keys (p : Key b) : p ∈ keys b := by
  obtain ⟨c,i⟩ := p
  cases c <;> simp [keys]

theorem once (b : ℕ) : (keys b).Nodup := by
  have inj (a : Bool) : Function.Injective (fun i : Fin (chunks b) => (a,i)) :=
    fun _ _ h => congrArg Prod.snd h
  rw [keys,List.nodup_append]
  exact ⟨(List.nodup_finRange _).map (inj false),
    (List.nodup_finRange _).map (inj true),by simp⟩

end Fourier.RectangleSchedule.UnitGrid.Chunks
