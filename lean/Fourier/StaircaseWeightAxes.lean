import Fourier.StaircaseWeightFourier
import Fourier.StaircaseWeightGrid

/-!
# Independent input and output actions of the actual Fourier blocks

Both axes use the same public block positions and their own independent
memory indices. Empty blocks carry the trivial group. All starts, lengths
and multiplicities are given by the split in the current paper.
-/

noncomputable section
open scoped Classical
namespace Fourier.Staircase.Cut.Axes
open Young RectangleSchedule.UnitGrid Contents Contents.Reading.Bank Carrier.Circuit Strip
open Bands

abbrev Key (b : ℕ) := Bool × Fin (slots b)
variable {n b : ℕ}

def count (n : ℕ) (i : Key b) := min (b/M) (n - i.2.val * (b/M))

def interval (n : ℕ) (i : Key b) : Slots n (count n i) where
  offset := min n (i.2.val * (b/M))
  fit := by unfold count; omega

def ids (b : ℕ) : List (Key b) :=
  (List.finRange (slots b)).map (Prod.mk false) ++ (List.finRange (slots b)).map (Prod.mk true)

theorem once (b : ℕ) : (ids b).Nodup := by
  have inj (a : Bool) : Function.Injective (fun i : Fin (slots b) => (a,i)) :=
    fun _ _ h => congrArg Prod.snd h
  rw [ids,List.nodup_append]
  exact ⟨(List.nodup_finRange _).map (inj false),
    (List.nodup_finRange _).map (inj true),by simp⟩

theorem all (i : Key b) : i ∈ ids b := by
  rcases i with ⟨a,i⟩
  cases a <;> simp [ids]

def embed (n : ℕ) (a : Bool) (i : Key b) : GroupN (count n i) →* GroupN n :=
  if i.1 = a then (interval n i).perm else 1

private theorem apart {i j : Key b} (h : i.2 < j.2) :
    (interval n i).offset + count n i ≤ (interval n j).offset := by
  have le : i.2.val + 1 ≤ j.2.val := h
  have gap := Nat.mul_le_mul_right (b/M) le
  rw [Nat.succ_mul] at gap
  simp only [interval,count]
  omega

private theorem commute_perm {i j : Key b} (h : i.2 < j.2)
    (f : GroupN (count n i)) (g : GroupN (count n j)) :
    (interval n i).perm f * (interval n j).perm g =
      (interval n j).perm g * (interval n i).perm f := by
  have hi := (interval n i).supported f
  have hj := (interval n j).supported g
  have gap := apart (n := n) h
  ext u
  simp only [Equiv.Perm.mul_apply]
  by_cases t : u.val < (interval n j).offset
  · have p := (hi.side (Or.inr gap) u).mpr t
    rw [hj u (Or.inl t),hj _ (Or.inl p)]
  · have p := mt (hj.side (Or.inl le_rfl) u).mp t
    rw [hi _ (Or.inr (gap.trans (le_of_not_gt p))),hi u (Or.inr (by omega))]

theorem commute (a : Bool) {i j : Key b} (h : i ≠ j)
    (f : GroupN (count n i)) (g : GroupN (count n j)) :
    embed n a i f * embed n a j g = embed n a j g * embed n a i f := by
  unfold embed
  split_ifs with hi hj <;> try simp only [MonoidHom.one_apply,one_mul,mul_one]
  have ne : i.2 ≠ j.2 := fun eq => h (Prod.ext (hi.trans hj.symm) eq)
  rcases lt_or_gt_of_ne ne with lt | gt
  · exact commute_perm lt f g
  · exact (commute_perm gt g f).symm

def incoming (n b : ℕ) : Family (count (b := b) n) (GroupN n) :=
  fun i g => input (embed n false i g) (embed n true i g)

def outgoing (n b : ℕ) : Family (count (b := b) n) (Label n) :=
  fun i g => output (embed n false i g) (embed n true i g)

theorem law (i : Key b) : Law (incoming n b i) := by
  constructor
  · intro v
    rw [incoming,map_one,map_one,input_one]
  · intro x y v
    simp only [incoming,input_mul,map_mul]

theorem independent (n b : ℕ) : Independent (incoming n b) := by
  intro i j h f g v
  simp only [incoming,input_mul,commute false h f g,commute true h f g]

theorem equivariant (i : Key b) :
    Across (incoming n b i) (outgoing n b i) (fourier n).toLinearMap := by
  intro g v
  exact output_at _ _ _

/-- First region has vertical images and horizontal domains. -/
def before (i : Key b) (_ : ℕ) : Orientation := if i.1 then .horizontal else .vertical
def after (i : Key b) (_ : ℕ) : Orientation := if i.1 then .vertical else .horizontal

abbrev File (n b : ℕ) := MemoryFile (count (b := b) n)

def run (s : Orientation) (split : File n b → Branch n) (v : GroupN n → ℂ) :=
  Bands.Bank.restoreAll (b/M) (outgoing n b) after (ids b) (fun m =>
    let r := split m
    let z := Bands.Bank.saveAll (b/M) (incoming n b) before (ids b) v m
    let E := fun i => r.atBand s (embed n false i) (embed n true i)
    r.right s (Bands.Bank.pivotAll (b/M) E before after (ids b) m (r.left s z)))

/-- Every choice of the split controlled by the saved file gives the same
exact two-index Fourier transform after the two output relabelings. -/
theorem run_eq (s : Orientation) (split : File n b → Branch n) (v : GroupN n → ℂ) :
    run s split v = put (Contents.Reading.Bank.blank _) (fourier n v) := by
  apply Eq.trans _ (Bands.Bank.direct_clear after (b/M) law equivariant (ids b) (once b) v)
  apply congrArg (Bands.Bank.restoreAll (b/M) (outgoing n b) after (ids b))
  funext m
  let r := split m
  let E : Bands.Bank.CutFamily (count (b := b) n) (r.State s) :=
    fun i => r.atBand s (embed n false i) (embed n true i)
  have sel : ∀ i ∈ ids b, Selected (b/M) (incoming n b i) (E i) (r.left s).toLinearMap (m i) :=
    fun i _ a _ => r.atBand_across s (embed n false i) (embed n true i) (b/M) a.1
  have pivot := Bands.Bank.pivot_all before after (fun _ => min_le_left _ _) law
    (independent n b) (ids b) (once b) m sel v
  exact (congrArg (r.right s) pivot).trans (r.endpoints s _)

end Fourier.Staircase.Cut.Axes
