import Fourier.PrimaryCalls

/-!
# Positions of the primary slab carriers

The slab's relative offset and size come from the actual packed
reading order. On the transported copy, a change of slab index
requires an action only on the corresponding *consecutive* physical
positions. No permutation of the whole scattered chunk is executed.
-/

noncomputable section
open scoped Classical
namespace Fourier.Primary
open Young Young.Cut.Panel Secondary Contents Contents.Reading.Bank Carrier.Circuit Layout

variable {n b : ℕ}

def delta (A : Shape n) (b l r : ℕ) :=
  Reading.position A b l r - Reading.position A b l 0

theorem delta_eq (A : Shape n) (b l r : ℕ) :
    Reading.position A b l 0 + delta A b l r = Reading.position A b l r :=
  Nat.add_sub_of_le (Reading.pos_mono A l (Nat.zero_le r))

theorem span (A : Shape n) (sch : Schedule b) (cap : n ≤ w b) (l : ℕ) :
    Reading.position A b l 0 + (Reading.block A l).card =
      Reading.position A b l (Reading.count b) := by
  rw [Reading.position_end A sch cap,Reading.position_start,Reading.position_start,Reading.block_size]

theorem slab_bound (A : Shape n) (sch : Schedule b) (cap : n ≤ w b)
    (l : ℕ) (r : Fin (Reading.count b)) :
    delta A b l r + Reading.volume A b l r ≤ (Reading.block A l).card := by
  have f := Reading.pos_mono (b := b) A l (show r.val+1 ≤ Reading.count b from r.isLt)
  rw [← Reading.position_next,← span A sch cap,← delta_eq A b l r] at f
  omega

theorem chunk_bound (A : Shape n) (sch : Schedule b) (cap : n ≤ w b)
    (l : ℕ) (r : Fin (Reading.count b)) :
    Reading.position A b l r + Reading.volume A b l r ≤ n := by
  have bnd := slab_bound A sch cap l r
  have lo := Reading.offset_le .horizontal A.val (Reading.first (l+1))
  rw [← Reading.block_size,A.property,← Reading.position_start A b l] at lo
  have e := delta_eq A b l r
  omega

theorem band_eq {m d : ℕ} {A : Shape n} {B : Shape m} (V : Band B A)
    (cap : d+m ≤ n) (eq : V.slot = (StripSeed.band d n m cap).slot) (g : GroupN m) :
    V.embed g = Benes.put d cap g := by
  induction g using PermLift.induction with
  | one => rw [map_one,map_one]
  | step p i k _ ih =>
    rw [map_mul,map_mul,ih,Band.embed_swap,Benes.put_swap,eq]
    rfl

theorem slab_perm (A : Shape n) (sch : Schedule b) (cap : n ≤ w b)
    (l : Fin (t b)) (r : Fin (Reading.count b)) (g : GroupN (Reading.volume A b l r)) :
    (Reading.carrier A b l r).embed g = Benes.put _ (chunk_bound A sch cap l r) g := by
  have eq : (Reading.carrier A b l r).slot =
      (StripSeed.band (Reading.position A b l r) n _ (chunk_bound A sch cap l r)).slot :=
    funext fun i => Fin.ext (Reading.carrier_pos A l r i)
  exact band_eq _ _ eq g

variable {N : ℕ} {P : Plan N} (A : Saved P b) (i : Key b)
  (l : Fin (t b)) (r : Fin (Reading.count b))

abbrev shape := A i.1 i.2
abbrev tag := Chunks.tag i l
abbrev size := Reading.volume (shape A i) b l r

def location (xs : List Slot) :=
  Secondary.start (volume A) (tag i l) P.a xs + delta (shape A i) b l r

theorem width_tag :
    volume A (tag i l) = (Reading.block (shape A i) l).card := by
  simp only [tag,Chunks.tag,volume,dif_pos i.2.isLt]

theorem size_bound : size A i l r ≤ u b := Reading.volume_le _ _ _ _

theorem room (sch : Schedule b) : delta (shape A i) b l r + size A i l r ≤ volume A (tag i l) := by
  rw [width_tag]
  exact slab_bound _ sch (min_le_left _ _) _ _

variable {xs : List Slot} {ms : List Move} (sch : Schedule b) (small : P.x + P.y ≤ b)
  (tr : Trace (initial false (t b) (chunks b)) ms xs)

include sch small tr

theorem fits : location A i l r xs + size A i l r ≤ N := by
  have orig := Chunks.tag_loc A (stop sch) (covered sch small A) i l.isLt
  have lim := Chunks.width_fit A (covered sch small A)
  rw [width_perm _ tr.perm] at lim
  have h := start_fit (tr.perm.mem_iff.mp orig.mem) lim
  have e := room A i l r sch
  unfold location tag at *
  omega

theorem moved (a : Fin N) (k : Fin (size A i l r))
    (pos : a.val = Chunks.offset P (w b) false i + Reading.position (shape A i) b l r + k.val) :
    ((Secondary.run N (volume A) P.a ms).perm a).val = location A i l r xs + k.val := by
  have cv := covered sch small A
  have loc := Chunks.tag_loc A (stop sch) cv i l.isLt
  let d := delta (shape A i) b l r
  have lim : d+k.val < volume A (tag i l) := by
    have e := room A i l r sch
    dsimp [d];omega
  have f := start_loc loc.mem (volume A) P.a (d+k.val)
  have pos' : Secondary.start (volume A) (tag i l) P.a (initial false (t b) (chunks b)) +
      (d+k.val) = a.val := by
    rw [Chunks.tag_start A (stop sch) cv i l.isLt,pos]
    have e := delta_eq (shape A i) b l r
    rw [Reading.position_start] at e
    unfold d shape at *
    omega
  rw [pos'] at f
  have y := tr.transport (Chunks.width_fit A cv) a lim f
  rw [location,Nat.add_assoc]
  exact y.unique (start_loc (tr.perm.mem_iff.mp loc.mem) _ _ _)
    (tr.perm.nodup_iff.mp (Secondary.unique _ _ _))

end Fourier.Primary
