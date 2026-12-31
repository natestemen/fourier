import Fourier.StaircaseExchangeRequests

/-!
# Ordered calls of the large exchange

The parent width is public. A tagged chunk fits one extraction at
each end, and its occupied bands fit the public ranked batch even if
the area order differs from one branch to another. Both active sweeps
use the parent's width and split. Their calls occur between the second
and third passes at the primary level.
-/

namespace Fourier.Staircase.Exchange
open Secondary
open Young.Cut.Panel (Plan)

variable {j b x w N : ℕ}

def enabled (p : Bool → ℕ) (j : ℕ) :=
  (Chunks.keys j).filter fun i => i.2.val < p i.1

theorem enabled_count {p : Bool → ℕ} (h : ∀ d, p d ≤ j) :
    (enabled p j).length = p false+p true := by
  have side (d : Bool) :
      (((List.finRange j).map (Prod.mk d)).filter fun i => i.2.val < p i.1).length = p d := by
    rw [List.filter_map,List.length_map]
    have e := paid_range p d (h d)
    rw [paid,← List.map_coe_finRange_eq_range,List.filter_map,List.length_map] at e
    exact e
  rw [enabled,Chunks.keys,List.filter_append,List.length_append,side,side]

theorem skipped_zero {P : Plan N} (hx : x ≤ b) (hw : 0 < w) (inside : Within x b P)
    (i : Chunks.Key j) (notEnabled : i ∉ enabled (pad x b w) j) :
    Chunks.amount P w i = 0 := by
  apply inside.zero hx hw i
  by_contra! h
  exact notEnabled (List.mem_filter.mpr ⟨Chunks.member i,by simpa⟩)

theorem skipped_absent {P : Plan N} {A : Shapes P w j}
    (hx : x ≤ b) (hw : 0 < w) (inside : Within x b P)
    (i : Chunks.Key j) (notEnabled : i ∉ enabled (pad x b w) j) (n : ℕ) :
    volume A (Chunks.tag i n) = 0 := by
  apply inside.none hx hw i _ n
  by_contra! h
  exact notEnabled (List.mem_filter.mpr ⟨Chunks.member i,by simpa⟩)

theorem ranked_fit {P : Plan N} (A : Shapes P w j) (i : Chunks.Key j)
    {l k : ℕ} (h : (l,k) ∈ Bands.jobs (A i.1 i.2) w) :
    Bands.area (A i.1 i.2) l ≤ w / (k+1) :=
  Bands.job_fit _ (by exact Nat.min_le_left _ _) h

theorem ranked_calls {P : Plan N} (A : Shapes P w j) (i : Chunks.Key j) (m : ℕ) :
    ((Bands.jobs (A i.1 i.2) w).flatMap fun y => Staircase.pair m (w/(y.2+1))) =
      batch m w (ranks w) := Bands.job_calls _ _ _

def Request.calls (m w : ℕ) (active : List Call) : Request → List Call
  | .batch => Staircase.batch m w (ranks w)
  | .active => active

def calls (m w j : ℕ) (p : Bool → ℕ) (active : List Call) (bs : List Bin) :=
  let ends := copies (enabled p j).length (Staircase.pair m w)
  ends ++ (requests p (script bs j)).flatMap (Request.calls m w active) ++ ends

def insideCalls (m b x : ℕ) :=
  let w := blockWidth b
  calls m w (chunks b) (pad x b w) [] (secondary (ranks w))

noncomputable def largeCalls (m b x : ℕ) :=
  let w := blockWidth b
  calls m w (chunks b) (pad x b w) (insideCalls m b x)
    (primary w (Primary.cutWidth b m) (ranks w))

theorem ordered_calls {p : Bool → ℕ} (hp : ∀ d, p d ≤ j) (m w : ℕ)
    (active : List Call) (bs : List Bin) :
    calls m w j p active bs =
      let k := p false+p true
      let ends := copies k (Staircase.pair m w)
      let turn := copies k (batch m w (ranks w))
      ends ++ (turn ++ turn ++ copies (exceptions (sweep bs j)).length active ++ turn) ++ ends := by
  simp only [calls,enabled_count hp,requests_script p hp,List.flatMap_append,
    List.flatMap_replicate,Request.calls,copies]

theorem copies_sub {a c : ℕ} (h : a ≤ c) (xs : List Call) :
    (copies a xs).Sublist (copies c xs) :=
  ((List.replicate_sublist_replicate xs).mpr h).flatten

theorem inside_order (hx : x ≤ b) (big : M ≤ b) (m : ℕ) :
    (insideCalls m b x).Sublist (activeOrder m b (bands b)) := by
  have h := pad_sum hx (block_pos big)
  have e := copies_sub h (Staircase.pair m (blockWidth b))
  have t := copies_sub h (batch m (blockWidth b) (bands b))
  have hp : ∀ d, pad x b (blockWidth b) d ≤ chunks b := pad_le hx _
  simp only [insideCalls,ordered_calls hp,no_secondary,List.length_nil,
    show copies 0 [] = [] by rfl,List.append_nil,activeOrder,List.append_assoc]
  exact e.append (t.append (t.append (t.append e)))

theorem large_order (hx : x ≤ b) (big : M ≤ b) (m : ℕ) :
    (largeCalls m b x).Sublist (exchangeOrder m b (bands b)) := by
  have h := pad_sum hx (block_pos big)
  have e := copies_sub h (Staircase.pair m (blockWidth b))
  have t := copies_sub h (batch m (blockWidth b) (bands b))
  have a := inside_order hx big m
  have two (v z s j : ℕ) : (exceptions (sweep (primary v z s) j)).length = 2 := by
    rw [← List.length_map (f := exception),two_primary]
    rfl
  have dup (xs : List Call) : copies 2 xs = xs ++ xs := by
    change xs ++ (xs ++ []) = _
    rw [List.append_nil]
  have hp : ∀ d, pad x b (blockWidth b) d ≤ chunks b := pad_le hx _
  simp only [largeCalls,ordered_calls hp,two,dup,exchangeOrder,List.append_assoc]
  exact e.append (t.append (t.append (a.append (a.append (t.append e)))))

theorem large_fits {m : ℕ} (hx : x ≤ b) (big : M ≤ b) (dense : m^3 < b^8) :
    FitsCalls ⟨.exchange,b,m⟩ (largeCalls m b x) := by
  apply FitsCalls.of_order
  simp only [orderedChildren,Nat.not_lt.mpr big,if_false,Nat.not_le.mpr dense]
  exact (large_order hx big m).subperm

end Fourier.Staircase.Exchange
